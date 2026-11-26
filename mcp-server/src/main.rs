//! `vgw-mcp` — MCP server exposing the vector-graph-of-worlds engine as
//! memory tools. Two transports:
//!
//!   vgw-mcp --db my.db stdio          # for Claude Code / any stdio client
//!   vgw-mcp --db my.db http --port 8787
//!
//! The HTTP mode speaks streamable HTTP per MCP spec 2025-06-18. Loopback-
//! only by default (DNS-rebinding protection); broaden with --host.

mod scope;
mod server;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService,
    session::local::LocalSessionManager,
};
use rmcp::ServiceExt;
use vgw_engine::Store;

use crate::server::MemoryServer;

#[derive(Parser)]
#[command(name = "vgw-mcp", version, about = "vgw-engine memory exposed as MCP tools")]
struct Cli {
    /// Path to the store's SQLite database. Created on first run.
    #[arg(long, global = true, default_value = "worlds.db")]
    db: PathBuf,

    #[command(subcommand)]
    cmd: Transport,
}

#[derive(Subcommand)]
enum Transport {
    /// JSON-RPC over stdio (default MCP transport; what Claude Code uses).
    Stdio,
    /// Streamable HTTP per MCP spec 2025-06-18.
    Http {
        #[arg(long, default_value_t = 8787)]
        port: u16,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Disable host allowlist (NOT recommended for public deployments).
        #[arg(long)]
        disable_host_check: bool,
    },
}

fn init_tracing() {
    // Tracing to stderr only — stdout is reserved for JSON-RPC in stdio mode.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .try_init();
}

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    let cli = Cli::parse();
    let db_path = cli.db.canonicalize().unwrap_or(cli.db.clone());
    // scope.rs opens a parallel Connection via this env var — see comment
    // in scope::open_con. The engine's Store intentionally doesn't expose
    // its raw Connection.
    std::env::set_var("VGW_MCP_DB_PATH", &db_path);

    match cli.cmd {
        Transport::Stdio => {
            let store = Store::open(&db_path)?;
            let server = MemoryServer::new(store);
            let running = server
                .serve((tokio::io::stdin(), tokio::io::stdout()))
                .await?;
            running.waiting().await?;
        }
        Transport::Http {
            port,
            host,
            disable_host_check,
        } => {
            let db_path = db_path.clone();
            let mut config = StreamableHttpServerConfig::default();
            if disable_host_check {
                config = config.disable_allowed_hosts();
            } else {
                config = config.with_allowed_hosts([host.clone(), format!("{host}:{port}")]);
            }
            // Factory rebuilds a Store per connection attempt — `Store`
            // isn't Clone so we re-open on each new session.
            let factory_db = db_path.clone();
            let service = StreamableHttpService::<MemoryServer, _>::new(
                move || {
                    let store = Store::open(&factory_db).map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })?;
                    Ok(MemoryServer::new(store))
                },
                Arc::new(LocalSessionManager::default()),
                config,
            );
            let router = axum::Router::new().fallback_service(
                tower::ServiceBuilder::new().service(service),
            );
            let addr: std::net::SocketAddr = format!("{host}:{port}").parse()?;
            let listener = tokio::net::TcpListener::bind(addr).await?;
            eprintln!("vgw-mcp http listening on http://{addr}/ (db: {})", db_path.display());
            axum::serve(listener, router).await?;
        }
    }
    Ok(())
}
