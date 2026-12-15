import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory


def extract_fragments(page):
    fragments = {}
    lines = page.read_text(encoding="utf-8").splitlines(keepends=True)
    index = 0
    while index < len(lines):
        marker = re.fullmatch(r"<!-- compile-fragment: ([a-z][a-z0-9-]*) -->", lines[index].rstrip())
        if not marker:
            if lines[index].startswith("```cpp") or lines[index].startswith("<!-- compile-fragment:"):
                raise ValueError(f"{page}:{index + 1}: expected a named C++ fragment")
            index += 1
            continue
        name = marker[1]
        if name in fragments or index + 1 >= len(lines) or lines[index + 1].rstrip() != "```cpp":
            raise ValueError(f"{page}:{index + 1}: duplicate fragment or missing C++ fence: {name}")
        start = index + 2
        index = start
        while index < len(lines) and not lines[index].startswith(("```", "<!-- compile-fragment:")):
            index += 1
        if index == len(lines) or lines[index].rstrip() != "```" or not "".join(lines[start:index]).strip():
            raise ValueError(f"{page}:{start + 1}: empty or unclosed C++ fragment: {name}")
        fragments[name] = f'#line {start + 1} "{page.as_posix()}"\n' + "".join(lines[start:index])
        index += 1
    return fragments


def tool_info(tool):
    result = subprocess.check_output(["scram", "tool", "info", tool], text=True)
    return dict(re.findall(r"^(\w+)\+?=(.*)$", result, re.MULTILINE))


def main():
    area = Path(os.environ["CMSSW_BASE"])
    examples = Path(__file__).resolve().parent
    docs = examples.parents[1] / "doc"
    pages = [docs / f"ed-{topic}.md" for topic in ("declaring-outputs", "declaring-inputs", "retrieving-products")]
    sources = [examples / "TrackOutputs.cc", examples / "TrackInputs.cc"]
    fragments = {}
    for page in pages:
        extracted = extract_fragments(page)
        if not extracted:
            raise ValueError(f"{page}: no C++ fragments")
        if duplicates := fragments.keys() & extracted.keys():
            raise ValueError(f"{page}: duplicate C++ fragments: {', '.join(sorted(duplicates))}")
        fragments.update(extracted)
    includes = [
        name
        for source in sources
        for name in re.findall(r"^#include <([a-z][a-z0-9-]*)\.inc>$", source.read_text(), re.MULTILINE)
    ]
    if not includes or len(includes) != len(fragments) or set(includes) != fragments.keys():
        raise ValueError(f"{docs}: C++ fragments and harness includes do not match")

    compiler_tool = os.environ["SCRAM_ARCH"].rsplit("_", 1)[-1].rstrip("0123456789") + "-cxxcompiler"
    compiler = tool_info(compiler_tool)
    standard = next(flag for flag in shlex.split(compiler["CXXFLAGS"]) if flag.startswith("-std="))
    flags = [f"-D{define}" for define in shlex.split(compiler.get("CPPDEFINES", ""))]
    for path in (area, os.environ.get("CMSSW_RELEASE_BASE"), os.environ.get("CMSSW_FULL_RELEASE_BASE")):
        if path:
            flags.extend(["-I", str(Path(path) / "src")])
    for tool in ("boost_header", "root_interface", "tbb"):
        info = tool_info(tool)
        for path in shlex.split(info["INCLUDE"]):
            flags.extend(["-isystem", path])
        flags.extend(f"-D{define}" for define in shlex.split(info.get("CPPDEFINES", "")))

    with TemporaryDirectory() as directory:
        command = [compiler["CXX"], standard, "-c", "-I", directory, *flags]
        for name, text in fragments.items():
            (Path(directory) / f"{name}.inc").write_text(text, encoding="utf-8")
        for source in sources:
            subprocess.run([*command, source, "-o", Path(directory) / (source.stem + ".o")], check=True)
    print(f"Compiled {len(fragments)} fragments from {len(pages)} ED reference pages")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
