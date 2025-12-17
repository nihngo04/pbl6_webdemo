import ast
import sys
from pathlib import Path
from collections import defaultdict

# Mapping tên import -> tên package pip (một số thư viện khác tên)
IMPORT_TO_PIP = {
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "sklearn": "scikit-learn",
    "yaml": "PyYAML",
}

# Những module thuộc standard library (không cần pip)
# (không đầy đủ 100%, nhưng đủ dùng; sẽ lọc thêm bằng sys.stdlib_module_names nếu có)
STD_FALLBACK = {
    "os","sys","re","math","json","time","glob","pathlib","typing","logging",
    "subprocess","collections","itertools","functools","dataclasses","threading",
    "multiprocessing","queue","shutil","tempfile","traceback","urllib","http",
}

def top_module(name: str) -> str:
    return name.split(".", 1)[0]

def is_stdlib(mod: str) -> bool:
    std = getattr(sys, "stdlib_module_names", None)
    if std is not None:
        return mod in std
    return mod in STD_FALLBACK

def parse_imports(py_file: Path):
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    except UnicodeDecodeError:
        tree = ast.parse(py_file.read_text(encoding="latin-1"), filename=str(py_file))
    except Exception:
        return []

    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imports.append((top_module(a.name), py_file))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append((top_module(node.module), py_file))
    return imports

def main():
    root = Path(".").resolve()
    py_files = [p for p in root.rglob("*.py") if ".venv" not in p.parts and "__pycache__" not in p.parts]

    used = defaultdict(set)  # module -> set(files)
    for f in py_files:
        for mod, src in parse_imports(f):
            if not mod or is_stdlib(mod):
                continue
            used[mod].add(src.relative_to(root))

    print(f"Scanned {len(py_files)} python files.\n")

    # In danh sách module import + file sử dụng
    print("=== Third-party imports (by module) ===")
    for mod in sorted(used.keys()):
        pip_name = IMPORT_TO_PIP.get(mod, mod)
        files = ", ".join(map(str, sorted(used[mod])[:8]))
        more = "" if len(used[mod]) <= 8 else f" (+{len(used[mod]) - 8} more)"
        print(f"- {mod:18s} -> pip: {pip_name:18s} | used in: {files}{more}")

    # Gợi ý requirements tối thiểu (theo import)
    print("\n=== Suggested minimal requirements (from imports) ===")
    reqs = sorted({IMPORT_TO_PIP.get(m, m) for m in used.keys()})
    for r in reqs:
        print(r)

if __name__ == "__main__":
    main()
