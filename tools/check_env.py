import sys
import subprocess
from pathlib import Path

def run(cmd: list[str]) -> str:
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)

def main():
    print("Python:", sys.version)
    print("Executable:", sys.executable)
    print("Venv prefix:", sys.prefix)

    # 1) liệt kê package đã cài
    print("\n=== pip list ===")
    print(run([sys.executable, "-m", "pip", "list"]))

    # 2) export requirements khóa version
    out = Path("requirements_freeze.txt")
    txt = run([sys.executable, "-m", "pip", "freeze"])
    out.write_text(txt, encoding="utf-8")
    print(f"Saved: {out.resolve()}")

    # 3) check xung đột dependency (rất hữu ích)
    print("\n=== pip check ===")
    try:
        print(run([sys.executable, "-m", "pip", "check"]))
    except subprocess.CalledProcessError as e:
        print(e.output)

if __name__ == "__main__":
    main()
