"""Build and verify the portable TIFS project from the revised manuscript."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

PAPER = Path(__file__).resolve().parent
CONTROLS = (
    "README_OVERLEAF.md", "TIFS_MANUSCRIPT_GUIDE.zh-CN.md", "TIFS_INDEPENDENT_REVIEW.zh-CN.md",
    "COVER_LETTER.md", "CLAIM_SOURCE_MAP.md", "CLAIM_NUMBER_INDEX.csv",
    "EVIDENCE_SOURCES.json", "COMPUTE_EVIDENCE_MANIFEST.json", "SCHEMATIC_EVIDENCE.json",
    "BASELINE_PRESENTATION_AUDIT.md", "OOB_STATUS.json", "PRIOR_WORK_DISCLOSURE.md",
    "RELATED_MANUSCRIPT_DISCLOSURE.zh-CN.md", "generate_compute_evidence.py",
    "author_metadata.example.tex",
)
TITLES = {
    "main": {"Introduction":"design,fr,matched,perturb", "Related Work":"design,edition",
             "System Model and Research Motivation":"design,lora", "Proposed Hierarchical RF Tokenization":"design,fr",
             "Experimental Setup":"lora,native", "Performance Across Receivers":"native,native_cost",
             "Matched Tokenizer Budgets":"matched,reconciliation,fr",
             "Measured Inference Costs":"matched_cost", "Analyzing RF Token Discrimination":"factor",
             "Source Feature Geometry":"geometry",
             "Timing and Carrier Frequency Interventions":"perturb,sync",
             "Decomposing Feature Changes":"perturb",
             "Cross-Waveform Stress Test and Scope":"wisig,disclosure",
             "Conclusion":"matched,matched_cost,perturb"},
    "supplement": {"LoRa Cohorts and Baseline Reproduction":"lora,native,disclosure,matched,reconciliation",
                   "Primary Baseline Implementations":"native", "Additional Adaptations":"native",
                   "Tokenizer Controls and Feature Diagnostics":"factor,matched",
                   "Effective Kernels and Source Geometry":"geometry,factor",
                   "Receiver and Synchronization Diagnostics":"native,sync",
                   "Matched-Budget Training and Perturbation Protocols":"matched,reconciliation,matched_cost,fr",
                   "Common-Content Interventions":"perturb", "Cost and Cross-Waveform Evaluation":"native_cost,wisig"},
    "cover_letter": {},
}
TABLES = {
    "external":"native", "hyperparameters":"lora,design,native_cost",
    "s46_summary":"matched,fr", "s46_fits":"matched", "s46_cost":"matched_cost",
    "s48_interventions":"perturb", "wisig":"wisig", "bn_gelu":"factor",
    "lora_protocol_context":"native,disclosure", "paired_gul":"native", "source_geometry":"geometry",
}
PDF_NAMES = {
    "main": "HStem_TIFS_Manuscript.pdf",
    "supplement": "HStem_TIFS_Supplement.pdf",
    "cover_letter": "HStem_TIFS_Cover_Letter.pdf",
}
LIMITS = {"main":13, "supplement":6, "cover_letter":1}
INPUT = re.compile(r"\\input\{([^}]+)\}")
FIGURE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
HEADING = re.compile(r"\\(?:sub)?section\*?\{([^}]+)\}")
NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\\%)?")


def compiled_sources():
    roots = {f"{stem}.tex" for stem in PDF_NAMES}
    sources = set(roots)
    graphics = set()
    for root in sorted(roots):
        body = (PAPER/root).read_text(encoding="utf-8-sig")
        sources.update(INPUT.findall(body))
        graphics.update(f"figures/{f}" for f in FIGURE.findall(body))
    return sorted(sources), sorted(graphics)


def index_numbers(sources):
    default = {"main":"edition,matched,fr,matched_cost,perturb", "supplement":"edition",
               "cover_letter":"matched,matched_cost,perturb,disclosure", "algorithm_hstem":"design,lora"}
    with (PAPER/"CLAIM_NUMBER_INDEX.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("file","line","evidence_keys","tokens","tex_context"))
        for file in sources:
            stem = Path(file).stem
            keys = TABLES.get(stem,default.get(stem,"edition"))
            for index,text in enumerate((PAPER/file).read_text(encoding="utf-8-sig").splitlines(),1):
                heading = HEADING.match(text)
                if heading and heading[1] in TITLES.get(stem,{}):
                    keys = TITLES[stem][heading[1]]
                content = re.sub(r"\\(?:cite|label|ref|eqref)\{[^}]+\}", "", text)
                if text.lstrip().startswith("%"):
                    continue
                values = NUMBER.findall(content)
                if values:
                    writer.writerow((file,index,keys,"; ".join(values),text.strip()))


def check_pdf(pdf):
    info = subprocess.check_output(["pdfinfo", str(pdf)], text=True, errors="replace")
    page_count = int(re.search(r"(?m)^Pages:\s+(\d+)", info)[1])
    font_lines = subprocess.check_output(["pdffonts", str(pdf)], text=True).splitlines()[2:]
    assert font_lines and all(line.split()[-5] == "yes" and "Type 3" not in line for line in font_lines), pdf
    assert "612 x 792 pts (letter)" in info, pdf
    return page_count, len(font_lines)


def compile_project(stem, work, output):
    command = ["latexmk", "-pdf", "-pdflatex=pdflatex -no-shell-escape %O %S", "-interaction=nonstopmode",
               "-halt-on-error", "-file-line-error", f"-outdir=build_{stem}", f"{stem}.tex"]
    result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    transcript = work/f"build_{stem}"/f"{stem}.log"
    if result.returncode:
        raise RuntimeError(result.stdout.decode(errors="replace")[-6000:])
    log = transcript.read_text(encoding="utf-8", errors="replace")
    bad = re.search(r"Overfull \\[hv]box|(?:Reference|Citation).*undefined|"
                    r"undefined references|Label.*multiply defined|Missing character:",log)
    if bad:
        raise RuntimeError(f"{stem}: {log[bad.start():bad.start()+230]}")
    pdf = transcript.with_suffix(".pdf")
    pages, embedded_fonts = check_pdf(pdf)
    assert 1 <= pages <= LIMITS[stem], f"{stem} has {pages} pages"
    shutil.copyfile(pdf,output/PDF_NAMES[stem])
    return {"pages":pages,"embedded_font_rows":embedded_fonts,"output_file":PDF_NAMES[stem]}


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    sources, graphics = compiled_sources()
    index_numbers(sources)
    filenames = sorted(set(sources+graphics+list(CONTROLS)+["references.bib"]))
    for name in graphics:
        if (PAPER/name).with_suffix(".svg").exists():
            filenames.append(str(Path(name).with_suffix(".svg")).replace("\\","/"))
    print(f"Packaging {len(filenames)} project files.",flush=True)
    with TemporaryDirectory(prefix="hstem_overleaf_",dir=output) as folder:
        parent = Path(folder)
        archive = parent/"HStem_TIFS_Overleaf.zip"
        with ZipFile(archive,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
            for filename in sorted(filenames):
                z.write(PAPER/filename, filename)
            for name in ("IEEEtran.cls","IEEEtran.bst"):
                path = subprocess.check_output(["kpsewhich",name],text=True).strip()
                z.write(path,name)
        extracted = parent/"project"
        with ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(extracted)
        with ThreadPoolExecutor(max_workers=3) as workers:
            compiled = {stem:workers.submit(compile_project,stem,extracted,output) for stem in PDF_NAMES}
            report = {stem:future.result() for stem,future in compiled.items()}
        shutil.copyfile(archive,output/archive.name)
        report["package"] = {"file":archive.name, "sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
                             "compilation":"pdfLaTeX on extracted ZIP with shell escape disabled"}
        (output/"HStem_TIFS_Build_Audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    for name in CONTROLS:
        if name.endswith((".md",".csv",".json")):
            shutil.copyfile(PAPER/name,output/name)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args().output.resolve())
