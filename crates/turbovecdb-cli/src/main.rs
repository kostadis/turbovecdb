use turbovecdb_core::database::{validate_name, CachedDatabase};
use turbovecdb_core::embedder::NoEmbedder;
use turbovecdb_core::index::TurbovecIndex;

type Db = CachedDatabase<NoEmbedder, TurbovecIndex>;

const USAGE: &str = "Usage: turbovecdb-cli --db <path> <add|query|count> --collection <name>
  add    --id <id> --vector <v1,v2,...> [--metadata <json>]
  query  --vector <v1,v2,...> --k <integer>
  count";

fn parse_vector(value: &str) -> Result<Vec<f32>, &'static str> {
    value
        .split(',')
        .map(|x| x.trim().parse().map_err(|_| "invalid float in --vector"))
        .collect()
}

fn result_to_json(r: &turbovecdb_core::types::QueryResult) -> serde_json::Value {
    let mut out = Vec::new();
    for i in 0..r.ids.len() {
        let mut obj = serde_json::Map::new();
        obj.insert("id".into(), serde_json::Value::String(r.ids[i].clone()));
        if i < r.distances.len() {
            obj.insert("score".into(), serde_json::json!(r.distances[i]));
        }
        if i < r.documents.len() {
            obj.insert("document".into(), serde_json::Value::String(r.documents[i].clone()));
        }
        if i < r.metadatas.len() {
            obj.insert("metadata".into(), serde_json::Value::String(r.metadatas[i].clone()));
        }
        if let Some(vecs) = &r.vectors {
            if i < vecs.len() {
                obj.insert("vector".into(), serde_json::json!(vecs[i]));
            }
        }
        out.push(serde_json::Value::Object(obj));
    }
    serde_json::Value::Array(out)
}

fn cmd_add(db: &Db, name: &str, id: String, raw: Vec<f32>, metadata: Option<String>) {
    let dim = raw.len();
    let vectors = ndarray::Array2::from_shape_vec((1, dim), raw).unwrap();

    let handle = db.collection(name, Some(dim as i64), 4, Some("cosine".into()), None, 5.0).unwrap();
    let mut coll = handle.lock().unwrap();

    let metadatas = metadata.map(|m| vec![m]);
    coll.add(vec![id.clone()], None, metadatas, Some(vectors)).unwrap();

    println!("{{\"ok\": true, \"id\": \"{}\"}}", id);
}

fn cmd_query(db: &Db, name: &str, raw: Vec<f32>, k: usize) {
    let dim = raw.len();
    let query_vec = ndarray::Array2::from_shape_vec((1, dim), raw).unwrap();

    let handle = db.collection(name, None, 4, None, None, 5.0).unwrap();
    let mut coll = handle.lock().unwrap();
    let result = coll.query(None, Some(query_vec), k, None, None, None).unwrap();

    println!("{}", serde_json::to_string(&result_to_json(&result)).unwrap());
}

fn cmd_count(db: &Db, name: &str) {
    let handle = db.collection(name, None, 4, None, None, 5.0).unwrap();
    let coll = handle.lock().unwrap();
    let n = coll.count().unwrap();

    println!("{{\"count\": {}}}", n);
}

fn run() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(1);
    let mut command = None;
    let mut db_path = None;
    let mut collection = None;
    let mut id = None;
    let mut vector = None;
    let mut metadata = None;
    let mut k = None;

    while let Some(arg) = args.next() {
        let slot = match arg.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "add" | "query" | "count" if command.is_none() => {
                command = Some(arg);
                continue;
            }
            "--db" => &mut db_path,
            "--collection" => &mut collection,
            "--id" => &mut id,
            "--vector" => &mut vector,
            "--metadata" => &mut metadata,
            "--k" => &mut k,
            _ => return Err("unexpected argument"),
        };
        if slot.is_some() {
            return Err("duplicate flag");
        }
        let value = args.next().ok_or("missing flag value")?;
        // Names and IDs are literal strings, even when they start with "--".
        let literal = matches!(arg.as_str(), "--collection" | "--id");
        if (!literal && value.starts_with("--")) || (value.is_empty() && arg != "--metadata") {
            return Err("missing flag value");
        }
        *slot = Some(value);
    }

    let db = Db::new(db_path.ok_or("--db required")?);
    let name = collection.ok_or("--collection required")?;
    validate_name(&name).map_err(|_| "invalid --collection name")?;
    match command.as_deref() {
        Some("add") if k.is_none() => {
            let id = id.ok_or("--id required")?;
            let raw = parse_vector(&vector.ok_or("--vector required")?)?;
            if let Some(json) = &metadata {
                serde_json::from_str::<serde_json::Value>(json)
                    .map_err(|_| "--metadata must be valid JSON")?;
            }
            cmd_add(&db, &name, id, raw, metadata);
        }
        Some("query") if id.is_none() && metadata.is_none() => {
            let raw = parse_vector(&vector.ok_or("--vector required")?)?;
            let k = k
                .ok_or("--k required")?
                .parse()
                .map_err(|_| "--k must be an integer")?;
            cmd_query(&db, &name, raw, k);
        }
        Some("count") if id.is_none() && vector.is_none() && k.is_none() && metadata.is_none() => {
            cmd_count(&db, &name);
        }
        Some(_) => return Err("flag not valid for this command"),
        None => return Err("expected add, query or count"),
    }
    Ok(())
}

fn main() {
    if let Err(message) = run() {
        eprintln!("{message}\n{USAGE}");
        std::process::exit(1);
    }
}
