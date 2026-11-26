//! End-to-end CLI test for Phase 4:
//!   ingest session-1 → ingest session-2 → merge-proposals →
//!   accept-merge → export-identity ⇒ both sessions' provenance visible.
//!
//! Drives the compiled `worlds` binary against a temp DB. Runs only when the
//! binary exists (cargo test ensures the workspace is built first, so this
//! holds in the normal test invocation).

use std::process::Command;

fn bin_path() -> String {
    // Tests run from the crate dir (CARGO_MANIFEST_DIR = engine/); the
    // workspace target dir is one level up.
    let manifest = env!("CARGO_MANIFEST_DIR");
    let candidates = [
        format!("{manifest}/../target/debug/worlds.exe"),
        format!("{manifest}/../target/release/worlds.exe"),
        format!("{manifest}/../target/debug/worlds"),
        format!("{manifest}/../target/release/worlds"),
    ];
    for c in &candidates {
        if std::path::Path::new(c).exists() {
            return c.clone();
        }
    }
    panic!(
        "worlds binary not found under {manifest}/../target/; run `cargo build --bin worlds` first"
    );
}

fn run(db: &str, args: &[&str]) -> (String, String, bool) {
    let out = Command::new(bin_path())
        .args(["--db", db])
        .args(args)
        .output()
        .expect("spawn worlds");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    (stdout, stderr, out.status.success())
}

fn run_with_stdin(db: &str, args: &[&str], stdin: &str) -> (String, String, bool) {
    use std::io::Write;
    use std::process::Stdio;
    let mut child = Command::new(bin_path())
        .args(["--db", db])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn worlds");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin.as_bytes())
        .unwrap();
    let out = child.wait_with_output().expect("wait");
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        out.status.success(),
    )
}

#[test]
fn phase4_cli_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let db = tmp.path().join("p4.db");
    let db_str = db.to_string_lossy().to_string();

    let session_1 = r#"{
      "entities": [
        {
          "name": "Sarah",
          "type": "Entity",
          "content": "Sarah from session 1",
          "aliases": [],
          "embedding": [0.95, 0.05, 0.1, 0.0, 0.0]
        }
      ],
      "edges": []
    }"#;
    let (out1, err1, ok1) = run_with_stdin(
        &db_str,
        &["ingest", "--source-id", "session-1", "--now", "1000"],
        session_1,
    );
    assert!(ok1, "session-1 ingest failed: {err1}");
    let r1: serde_json::Value = serde_json::from_str(&out1).unwrap();
    assert_eq!(r1["decisions"][0]["outcome"], "new");
    let sarah_hash = r1["resolved"][0].as_str().unwrap().to_string();

    let session_2 = r#"{
      "entities": [
        {
          "name": "the engineering lead",
          "type": "Entity",
          "content": "someone described as the engineering lead",
          "aliases": [],
          "embedding": [0.96, 0.02, 0.08, 0.0, 0.0]
        }
      ],
      "edges": []
    }"#;
    let (out2, err2, ok2) = run_with_stdin(
        &db_str,
        &["ingest", "--source-id", "session-2", "--now", "2000"],
        session_2,
    );
    assert!(ok2, "session-2 ingest failed: {err2}");
    let r2: serde_json::Value = serde_json::from_str(&out2).unwrap();
    assert_eq!(
        r2["decisions"][0]["outcome"], "matched:embedding",
        "session-2 must hit the embedding tier"
    );
    let same_as_edge = r2["same_as_edges"][0].as_str().unwrap().to_string();

    // Merge proposal should be listed as pending.
    let (mp_out, _, ok_mp) = run(&db_str, &["merge-proposals"]);
    assert!(ok_mp);
    assert!(
        mp_out.contains("[pending]"),
        "expected a pending proposal, got: {mp_out}"
    );

    // Before accept: equivalence class is just Sarah.
    let (exp_before, _, ok_b) = run(&db_str, &["export-identity", &sarah_hash]);
    assert!(ok_b);
    let before: serde_json::Value = serde_json::from_str(&exp_before).unwrap();
    assert_eq!(before["members"].as_array().unwrap().len(), 1);
    assert_eq!(before["sources"].as_array().unwrap().len(), 1);

    // Accept the merge.
    let (acc_out, acc_err, ok_a) = run(&db_str, &["accept-merge", &same_as_edge]);
    assert!(ok_a, "accept-merge failed: {acc_err}");
    assert!(acc_out.contains("accepted"));

    // After accept: both members and both sources appear.
    let (exp_after, _, ok_af) = run(&db_str, &["export-identity", &sarah_hash]);
    assert!(ok_af);
    let after: serde_json::Value = serde_json::from_str(&exp_after).unwrap();
    assert_eq!(after["members"].as_array().unwrap().len(), 2);
    let source_ids: Vec<String> = after["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["id"].as_str().unwrap().to_string())
        .collect();
    assert!(source_ids.contains(&"session-1".to_string()));
    assert!(source_ids.contains(&"session-2".to_string()));

    // Reject path: add a third session that resolves, then reject.
    let session_3 = r#"{
      "entities": [
        {
          "name": "engineering manager",
          "type": "Entity",
          "content": "engineering manager mentioned",
          "aliases": [],
          "embedding": [0.95, 0.08, 0.07, 0.0, 0.0]
        }
      ],
      "edges": []
    }"#;
    let (out3, _, ok3) = run_with_stdin(
        &db_str,
        &["ingest", "--source-id", "session-3", "--now", "3000"],
        session_3,
    );
    assert!(ok3);
    let r3: serde_json::Value = serde_json::from_str(&out3).unwrap();
    // If the resolver proposed a same_as, reject it and verify class size
    // didn't grow.
    if let Some(edge) = r3["same_as_edges"].as_array().and_then(|a| a.first()) {
        let eh = edge.as_str().unwrap();
        let (_, rej_err, ok_rej) = run(&db_str, &["reject-merge", eh]);
        assert!(ok_rej, "reject-merge failed: {rej_err}");
        let (exp_post, _, _) = run(&db_str, &["export-identity", &sarah_hash]);
        let post: serde_json::Value = serde_json::from_str(&exp_post).unwrap();
        assert_eq!(
            post["members"].as_array().unwrap().len(),
            2,
            "rejected merge must not grow the identity class"
        );
    }
}
