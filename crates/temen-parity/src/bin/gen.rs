//! Regenerate the checked-in parity & compatibility views: `cargo run -p temen-parity`.
//!
//! Two canonical matrices (INVARIANTS #15), each rendered as Markdown at the repo root and JSON
//! under `browser/web/assets/` for `browser/web/parity.html`:
//! 1. `OPS_PARITY.md` + `ops_parity.json` (pure ISA parity)
//! 2. `COMPATIBILITY.md` + `compatibility.json` (unified runtime compatibility)

use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/temen-parity -> repo root")
        .to_path_buf();

    let assets = root.join("browser").join("web").join("assets");
    std::fs::create_dir_all(&assets).expect("create browser/web/assets");

    let ops_md = root.join("OPS_PARITY.md");
    std::fs::write(&ops_md, temen_parity::render_markdown()).expect("write OPS_PARITY.md");
    eprintln!("wrote {}", ops_md.display());

    let ops_json = assets.join("ops_parity.json");
    std::fs::write(&ops_json, temen_parity::render_json()).expect("write ops_parity.json");
    eprintln!("wrote {}", ops_json.display());

    let compat_md = root.join("COMPATIBILITY.md");
    std::fs::write(&compat_md, temen_parity::render_compat_markdown())
        .expect("write COMPATIBILITY.md");
    eprintln!("wrote {}", compat_md.display());

    let compat_json = assets.join("compatibility.json");
    std::fs::write(&compat_json, temen_parity::render_compat_json())
        .expect("write compatibility.json");
    eprintln!("wrote {}", compat_json.display());
}
