//! The tree of folders beside the grid.

use std::path::{Path, PathBuf};

use deno_core::catalog::Folder;

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub path: String,
    /// The folder in the catalog this belongs to.
    pub folder_id: i64,
    pub children: Vec<Node>,
}

/// Each catalogued folder with the ones inside it that hold photos, and those on the way there.
pub fn tree(folders: &[Folder], directories: &[String]) -> Vec<Node> {
    folders
        .iter()
        .map(|folder| {
            let mut root = node(Path::new(&folder.path), folder.id);
            for directory in directories {
                if let Ok(inside) = Path::new(directory).strip_prefix(&folder.path) {
                    let names: Vec<_> = inside.components().collect();
                    let mut place = &mut root;
                    let mut path = PathBuf::from(&folder.path);
                    for name in names {
                        path.push(name);
                        let text = path.to_string_lossy();
                        let known = place.children.iter().position(|child| child.path == text);
                        let index = known.unwrap_or_else(|| {
                            place.children.push(node(&path, folder.id));
                            place.children.len() - 1
                        });
                        place = &mut place.children[index];
                    }
                }
            }
            sort(&mut root);
            root
        })
        .collect()
}

fn node(path: &Path, folder_id: i64) -> Node {
    let text = path.to_string_lossy().into_owned();
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned());
    Node {
        name: name.unwrap_or_else(|| text.clone()),
        path: text,
        folder_id,
        children: Vec::new(),
    }
}

fn sort(node: &mut Node) {
    node.children.sort_by_key(|child| child.name.to_lowercase());
    node.children.iter_mut().for_each(sort);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(nodes: &[Node]) -> String {
        let each = nodes.iter().map(|node| {
            let inside = names(&node.children);
            if inside.is_empty() {
                node.name.clone()
            } else {
                format!("{}({inside})", node.name)
            }
        });
        each.collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn folders_nest_and_the_ones_between_are_filled_in() {
        let folder = |id, path: &str| Folder {
            id,
            path: path.into(),
            added_at: String::new(),
        };
        let folders = [folder(1, "/RAW"), folder(2, "/RAWs")];
        let directories = [
            "/RAW/2026 May/b",
            "/RAW/2026 May/A",
            "/RAW",
            "/RAW/x/y/z",
            "/RAWs/one",
            "/else",
        ];
        let tree = tree(&folders, &directories.map(String::from));
        assert_eq!(names(&tree), "RAW(2026 May(A b) x(y(z))) RAWs(one)");
        assert_eq!(tree[0].children[0].children[0].path, "/RAW/2026 May/A");
        assert_eq!(tree[1].children[0].folder_id, 2);
    }
}
