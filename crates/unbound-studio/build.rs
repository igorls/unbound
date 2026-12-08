fn main() {
    println!("cargo:rerun-if-changed=../../studio/dist");
    println!("cargo:rerun-if-changed=../../studio/dist/index.html");
}
