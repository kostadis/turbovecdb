use std::path::PathBuf;
use std::process::Command;

fn binary_path() -> PathBuf {
    std::env::var("CARGO_BIN_EXE_TURBOVECDB_CLI").map(PathBuf::from).unwrap_or_else(|_| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("target")
            .join("debug")
            .join("turbovecdb-cli")
    })
}

fn unique_db() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("turbovecdb_test_{}", nanos));
    std::fs::create_dir_all(&dir).ok();
    dir.join("test.db").to_str().unwrap().to_string()
}

fn run(args: &[&str]) -> String {
    let output = Command::new(binary_path())
        .args(args)
        .output()
        .expect("failed to execute turbovecdb-cli");
    assert!(output.status.success(), "stderr: {}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8_lossy(&output.stdout).trim().to_string()
}

#[test]
fn help_does_not_require_a_database() {
    for flag in ["--help", "-h"] {
        let output = Command::new(binary_path()).arg(flag).output().unwrap();
        assert!(output.status.success(), "{flag}: {output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("Usage: turbovecdb-cli"));
        assert!(output.stderr.is_empty());
    }
}

#[test]
fn invalid_arguments_report_usage_instead_of_panicking() {
    let db = unique_db();
    let cases: &[&[&str]] = &[
        &[],
        &["--version"],
        &["count", "--collection", "test"],
        &["--db"],
        &["--db", &db, "count", "--collection"],
        &["--db", &db, "count", "--collection", ""],
        &["--db", &db, "add", "--collection", "test", "--id", "--vector", "1"],
        &["--db", &db, "count", "--collection", "test", "--k", "2"],
        &["--db", &db, "count", "--collection", "test", "--db", &db],
        &["--db", &db, "query", "--collection", "test", "--vector", "1"],
        &["--db", &db, "add", "--collection", "test", "--vector", "1"],
        &["--db", &db, "add", "--collection", "test", "--id", "a", "--vector", "x"],
        &["--db", &db, "query", "--collection", "test", "--vector", "1", "--k", "x"],
        &[
            "--db", &db, "add", "--collection", "test", "--vector", "1", "--id", "a",
            "--metadata", "not-json",
        ],
        &["--db", &db, "count", "--collection", "invalid name"],
    ];
    for args in cases {
        let output = Command::new(binary_path()).args(*args).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(output.stdout.is_empty(), "{args:?}");
        assert!(stderr.contains("Usage: turbovecdb-cli"), "{args:?}: {stderr}");
        assert!(!stderr.contains("panicked"), "{args:?}: {stderr}");
        assert!(!PathBuf::from(&db).exists(), "{args:?} created a database");
    }
}

#[test]
fn double_dash_names_and_ids_are_literal_values() {
    let db = unique_db();
    let vector = "1,0,0,0,0,0,0,0";
    run(&[
        "--db", &db, "add", "--collection", "--archive", "--id", "--old", "--vector", vector,
    ]);

    let count = run(&["--db", &db, "count", "--collection", "--archive"]);
    assert_eq!(count, r#"{"count": 1}"#);

    let out = run(&[
        "--db", &db, "query", "--collection", "--archive", "--vector", vector, "--k", "1",
    ]);
    let results: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(results[0]["id"], "--old");
}

#[test]
fn test_create_add_twice_and_count() {
    let db = unique_db();

    run(&["--db", &db, "add", "--collection", "test", "--id", "a", "--vector", "1,0,0,0,0,0,0,0"]);
    run(&["--db", &db, "add", "--collection", "test", "--id", "b", "--vector", "0,1,0,0,0,0,0,0"]);

    let out = run(&["--db", &db, "count", "--collection", "test"]);
    assert_eq!(out, r#"{"count": 2}"#);
}

#[test]
fn test_query_returns_results() {
    let db = unique_db();

    run(&["--db", &db, "add", "--collection", "test", "--id", "cat", "--vector", "1,0,0,0,0,0,0,0"]);
    run(&["--db", &db, "add", "--collection", "test", "--id", "dog", "--vector", "0,1,0,0,0,0,0,0"]);
    run(&["--db", &db, "add", "--collection", "test", "--id", "bird", "--vector", "0,0,1,0,0,0,0,0"]);

    let out = run(&["--db", &db, "query", "--collection", "test", "--vector", "0.9,0.1,0,0,0,0,0,0", "--k", "2"]);

    let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
    let results = parsed.as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["id"], "cat");
}

#[test]
fn test_cache_works_second_add_does_not_require_reinit() {
    let db = unique_db();

    run(&["--db", &db, "add", "--collection", "test", "--id", "x", "--vector", "1,0,0,0,0,0,0,0"]);
    run(&["--db", &db, "add", "--collection", "test", "--id", "y", "--vector", "0,1,0,0,0,0,0,0"]);

    let out = run(&["--db", &db, "count", "--collection", "test"]);
    assert_eq!(out, r#"{"count": 2}"#);
}
