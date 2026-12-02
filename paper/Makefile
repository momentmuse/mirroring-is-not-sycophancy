# Build the ICLR 2027 submission (main.tex).
#
#   make          -> regenerate statistics, then build main.pdf
#   make numbers  -> regenerate numbers.tex from analysis/results/ only
#   make check    -> the pre-submission checklist (pages, anonymity, TODOs)
#   make clean    -> remove build artifacts

.PHONY: all numbers check clean

# -bibtex-cond runs bibtex only if refs.bib actually exists, so the paper
# still builds while the bibliography is being assembled.
all: numbers
	latexmk -pdf -bibtex-cond -interaction=nonstopmode main.tex

numbers:
	python3 make_numbers.py
	@# the dyad generator also draws a figure and needs matplotlib, which lives in the analysis project
	cd ../analysis && uv run --quiet python ../paper/make_dyad_numbers.py || echo "dyad numbers not regenerated (needs uv + analysis env); using committed numbers_dyad.tex"
	python3 make_rubrics.py
	python3 make_materials.py

# ICLR 2027: 9 pages of MAIN TEXT at submission. The AI use statement,
# ethics and reproducibility statements, references and appendices do not
# count, so "body" below is measured up to the first of those headings.
# The page count is measured on a CLEAN build (annotations off) written to
# main_clean.pdf, so main.tex is never edited by the check. mdpad watches
# main.tex and would otherwise race any flag flip.
check: all
	@latexmk -pdf -bibtex-cond -interaction=nonstopmode -jobname=main_clean -usepretex='\def\cleanbuild{1}' main.tex >/dev/null 2>&1 || echo "clean build failed"
	@echo "--- pages, CLEAN build (ICLR: 9 pages main text; statements, refs, appendix excluded) ---"
	@pdfinfo main_clean.pdf | grep Pages
	@python3 -c "import subprocess as s, re; \
n=int(s.run(['pdfinfo','main_clean.pdf'],capture_output=True,text=True).stdout.split('Pages:')[1].split()[0]); \
pg=lambda p: s.run(['pdftotext','-f',str(p),'-l',str(p),'main_clean.pdf','-'],capture_output=True,text=True).stdout; \
prose=lambda t: len([w for w in t.split() if not re.fullmatch(r'\\d+', w)]); \
hasfloat=lambda t: bool(re.search(r'(Figure|Table) \\d+:', t)); \
cut=lambda t: min([t.lower().index(h) for h in ('ai use statement','ethics statement','reproducibility statement') if h in t.lower()] or [None]); \
refs=next((p for p in range(1,n+1) if cut(pg(p)) is not None), None); \
spill=prose(pg(refs)[:cut(pg(refs))]) if refs else 0; \
body=(refs if spill else refs-1) if refs else n; \
used=spill if spill else prose(pg(body)); \
full=[prose(pg(p)) for p in range(2,body) if not hasfloat(pg(p))]; \
cap=max(full) if full else 780; \
room=max(cap-used,0); \
print('body ends on page %d of 9 allowed; ~%d words used of ~%d on that page; headroom ~%d words%s' % (body, used, cap, room, '' if body<9 or room>40 else '   <-- AT LIMIT'))"
	@echo "--- anonymity: expect 'Anonymous authors', and NO real names ---"
	@pdftotext main.pdf - | grep -c -i "Anonymous author" || true
	@echo "--- iclrfinalcopy must stay commented out for submission ---"
	@grep -n "^\\\\iclrfinalcopy" main.tex || echo "ok (not active)"
	@echo "--- third-person check: these must NOT appear near the corpus ---"
	@pdftotext main.pdf - | grep -c -i "our corpus\|our platform\|we collected\|our previous work\|our earlier" || true
	@echo "--- unresolved annotations remaining ---"
	@grep -c '\\todo{\|\\note{\|\\who{' main.tex || true
	@echo "--- macros still reading ?? (missing analysis output) ---"
	@grep -c 'textbf{??}' numbers.tex || true
	@echo "--- hand-entered constants (should shrink, not grow) ---"
	@grep -c '^% source:' numbers.tex || true
	@echo "--- draft mode must be FALSE before submitting ---"
	@grep -n 'draftmodetrue\|draftmodefalse' main.tex

clean:
	latexmk -C
	latexmk -C -jobname=main_clean
	rm -f main.bbl main_clean.*
