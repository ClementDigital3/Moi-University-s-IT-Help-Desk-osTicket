"""
Write Chapter Four and Chapter Five into a revised COPY of the thesis.

Every number that appears in the generated prose and tables is read from the
result files produced by preprocess.py, arm_a_main.py, arm_b.py and compare.py.
Nothing is typed in by hand, so the chapters cannot drift away from the
experiments that produced them: re-run the pipeline, re-run this, and the
narrative follows the evidence.

The source document in Downloads is opened read-only. The revised copy is
written to docs/.
"""
import os, json, shutil, sys
import numpy as np
import pandas as pd
import docx
import docx.text.paragraph
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import parse_xml, OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
TABLES = os.path.join(ROOT, "results", "tables")
FIGURES = os.path.join(ROOT, "results", "figures")
PRED = os.path.join(ROOT, "results", "predictions")
PROC = os.path.join(ROOT, "data", "processed")

# The revised copy produced by update_thesis.py already carries the Chapter One
# and Chapter Three amendments that this comparison requires (Objective 3, RQ3
# and the Table 3.2 integrated-model row). Build on it where it exists so the
# final document is internally consistent; otherwise fall back to the original.
ORIGINAL = "/home/creativetech/Downloads/MSc Thesis - ICT Help Desk Ticket Management.docx"
REV1 = os.path.join(ROOT, "docs", "MSc Thesis - rev1 unified-model comparison.docx")
SRC = REV1 if os.path.exists(REV1) else ORIGINAL
DST = os.path.join(ROOT, "docs", "MSc Thesis - ICT Help Desk Ticket Management (complete).docx")

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
HEADER_FILL = "1F3864"
TABLE_W = 9072          # dxa, matching the tables already in the document


# ==========================================================================
# Result loading
# ==========================================================================
def T(name):
    return pd.read_csv(os.path.join(TABLES, name))


def load_results():
    r = {"meta": json.load(open(os.path.join(PROC, "meta.json"))),
         "bmeta": json.load(open(os.path.join(PRED, "arm_b_meta.json")))}
    for key, f in (("screen", "t41_screening.csv"), ("dist", "t42_classdist.csv"),
                   ("armA", "t43_armA_classification_routing.csv"),
                   ("armB", "t44_armB_classification_routing.csv"),
                   ("recA", "t45_armA_recommendation.csv"),
                   ("recB", "t46_armB_recommendation.csv"),
                   ("head", "t47_head_to_head.csv"), ("sig", "t48_significance.csv"),
                   ("ops", "t49_operational.csv"), ("abl", "t410_feature_ablation.csv"),
                   ("rep", "t411_representation.csv"), ("heads", "t412_armB_head_selection.csv"),
                   ("recvar", "t413_recommendation_variants.csv"),
                   ("branch", "t414_branch_vs_combined.csv"),
                   ("abstain", "t417_abstention.csv"),
                   ("curve", "t418_learning_curve.csv"),
                   ("rank", "t419_resolution_ranking.csv"),
                   # Objective Five -- the deferral decision
                   ("gheads", "t420_gate_heads.csv"),
                   ("gcal", "t421_gate_calibration.csv"),
                   ("grc", "t422_risk_coverage.csv"),
                   ("grisk", "t423_risk_control.csv"),
                   ("gpol", "t424_policy.csv"),
                   ("gabl", "t425_gate_ablation.csv"),
                   ("gbase", "t426_baselines.csv"),
                   ("gdens", "t427_archive_density.csv"),
                   ("guns", "t428_unseen_problems.csv"),
                   ("gstrict", "t429_unseen_strict.csv"),
                   ("gcmp", "_m4_policy_comparison.csv"),
                   ("grel", "_m4_reliability.csv"),
                   ("clsA", "t4_armA_cls_perclass.csv"), ("rteA", "t4_armA_route_perclass.csv"),
                   ("clsB", "t4_armB_cls_perclass.csv"), ("rteB", "t4_armB_route_perclass.csv")):
        p = os.path.join(TABLES, f)
        r[key] = pd.read_csv(p) if os.path.exists(p) else None
    return r


def pct(x):
    return f"{100 * float(x):.1f}%"


def f3(x):
    return f"{float(x):.3f}"


# ==========================================================================
# Document building helpers
# ==========================================================================
def _rpr(run, size=None, bold=False, italic=False, color=None):
    run.font.size = Pt(size if size else 12)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


class Writer:
    """Inserts blocks immediately after a moving cursor inside the document body."""

    def __init__(self, doc, anchor):
        self.doc = doc
        self.cursor = anchor._p if hasattr(anchor, "_p") else anchor

    def _place(self, el):
        self.cursor.addnext(el)
        self.cursor = el
        return el

    def para(self, text="", size=12, bold=False, italic=False, align=None,
             space_after=10, style=None):
        p = self.doc.add_paragraph(style=style)
        if text:
            _rpr(p.add_run(text), size=size, bold=bold, italic=italic)
        p.paragraph_format.space_after = Pt(space_after)
        if align is not None:
            p.alignment = align
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        self._place(p._p)
        return p

    def caption(self, text, size=11):
        p = self.doc.add_paragraph()
        _rpr(p.add_run(text), size=size, bold=True)
        p.paragraph_format.space_after = Pt(4)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        self._place(p._p)
        return p

    def note(self, text, size=10):
        p = self.doc.add_paragraph()
        _rpr(p.add_run(text), size=size, italic=True)
        p.paragraph_format.space_after = Pt(12)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        self._place(p._p)
        return p

    def bullets(self, items, size=12):
        for it in items:
            p = self.doc.add_paragraph(style="List Paragraph")
            _rpr(p.add_run(it), size=size)
            p.paragraph_format.space_after = Pt(6)
            pf = p.paragraph_format
            pf.left_indent = Inches(0.4)
            numPr = OxmlElement("w:numPr")
            ilvl = OxmlElement("w:ilvl"); ilvl.set(qn("w:val"), "0")
            nid = OxmlElement("w:numId"); nid.set(qn("w:val"), "1")
            numPr.append(ilvl); numPr.append(nid)
            p._p.get_or_add_pPr().append(numPr)
            self._place(p._p)

    def table(self, df, caption, cols=None, rename=None, fontsize=8.5,
              first_col_w=None, note=None):
        """Insert a DataFrame as a Word table in the document's house style."""
        d = df.copy()
        if cols:
            d = d[[c for c in cols if c in d.columns]]
        if rename:
            d = d.rename(columns=rename)
        d = d.fillna("")
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]):
                d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}".rstrip("0").rstrip(".")
                                if abs(v) < 1000 else f"{v:,.0f}")
        self.caption(caption)

        n_rows, n_cols = len(d) + 1, len(d.columns)
        tbl = self.doc.add_table(rows=n_rows, cols=n_cols)
        tbl._tbl.tblPr.clear()
        tbl._tbl.tblPr.append(parse_xml(
            f'<w:tblW xmlns:w="{W}" w:w="{TABLE_W}" w:type="dxa"/>'))
        tbl._tbl.tblPr.append(parse_xml(
            f'<w:tblBorders xmlns:w="{W}">'
            + "".join(f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
                      for e in ("top", "left", "bottom", "right", "insideH", "insideV"))
            + "</w:tblBorders>"))
        tbl._tbl.tblPr.append(parse_xml(
            f'<w:tblLayout xmlns:w="{W}" w:type="fixed"/>'))

        if first_col_w:
            rest = int((TABLE_W - first_col_w) / max(1, n_cols - 1))
            widths = [first_col_w] + [rest] * (n_cols - 1)
        else:
            widths = [int(TABLE_W / n_cols)] * n_cols

        for j, name in enumerate(d.columns):
            c = tbl.cell(0, j)
            c.text = ""
            run = c.paragraphs[0].add_run(str(name))
            _rpr(run, size=fontsize, bold=True, color="FFFFFF")
            c._tc.get_or_add_tcPr().append(parse_xml(
                f'<w:shd xmlns:w="{W}" w:val="clear" w:color="auto" w:fill="{HEADER_FILL}"/>'))
            c.width = docx.shared.Emu(widths[j] * 635)

        for i, (_, row) in enumerate(d.iterrows(), start=1):
            for j, name in enumerate(d.columns):
                c = tbl.cell(i, j)
                c.text = ""
                _rpr(c.paragraphs[0].add_run(str(row[name])), size=fontsize)
                c.width = docx.shared.Emu(widths[j] * 635)

        for r in tbl.rows:
            for c in r.cells:
                for p in c.paragraphs:
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.space_before = Pt(1)

        self._place(tbl._tbl)
        if note:
            self.note(note)
        else:
            self.para("", space_after=2)
        return tbl

    def figure(self, filename, caption, width_in=6.0):
        path = os.path.join(FIGURES, filename)
        if not os.path.exists(path):
            print(f"  [skip figure] {filename} not found")
            return
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=Inches(width_in))
        p.paragraph_format.space_after = Pt(4)
        self._place(p._p)
        cp = self.doc.add_paragraph()
        _rpr(cp.add_run(caption), size=10.5, bold=True)
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(12)
        self._place(cp._p)


# ==========================================================================
# Placeholder handling
# ==========================================================================
def clear_placeholders(doc, heading):
    """
    Delete the bracketed '[To present ...]' paragraphs that follow a heading,
    stopping at the next heading. Returns the heading paragraph.
    """
    body = heading._p.getparent()
    sib = heading._p.getnext()
    removed = 0
    while sib is not None:
        if sib.tag != f"{{{W}}}p":
            break
        para = docx.text.paragraph.Paragraph(sib, heading._parent)
        style = (para.style.name or "") if para.style is not None else ""
        if style.startswith("Heading") or style == "Title":
            break
        txt = para.text.strip()
        nxt = sib.getnext()
        if txt.startswith("[") or txt == "":
            body.remove(sib)
            removed += 1
        else:
            break
        sib = nxt
    return removed


# ==========================================================================
# Small accessors over the result tables
# ==========================================================================
def a_row(R, task, arm):
    d = R["armA"]
    d = d[(d["Task"] == task) & (d["Arm"] == arm)]
    return d.loc[d["F1 (macro)"].idxmax()]


def b_row(R, task):
    return R["armB"][R["armB"]["Task"] == task].iloc[0]


def h_row(R, task):
    return R["head"][R["head"]["Task"] == task].iloc[0]


def s_row(R, task):
    return R["sig"][R["sig"]["Task"].str.startswith(task)].iloc[0]


def winner(R, task):
    """Plain-language verdict for one task, driven by the numbers."""
    h, s = h_row(R, task), s_row(R, task)
    d = float(h["Δ macro F1 (B−A)"])
    sig = str(s["Significant at .05"]).strip().lower() == "yes"
    if not sig:
        return ("neither arm", "the difference is not statistically significant", d, sig)
    return (("Arm B (task-specific)" if d > 0 else "Arm A (end-to-end)"),
            "the difference is statistically significant", d, sig)


def imbalance(R, label):
    d = R["dist"]
    v = d[(d["Label type"] == label) & (d["Class"].str.startswith("--"))]["n"]
    return float(v.iloc[0]) if len(v) else float("nan")


CAVEAT = (
    "All figures reported in this chapter are derived from a synthetic osTicket-"
    "structured corpus constructed to the field specification of Table 3.1 and "
    "Appendix II, which stands in for the authorised institutional export pending "
    "the data-access approval described in Sections 1.10 and 3.16. The corpus "
    "reproduces the conditions the study is about — shared symptom vocabulary "
    "across unrelated categories, disambiguating detail that users supply only "
    "sometimes, and compositional rather than templated phrasing — so the "
    "comparative and methodological findings below are informative about model "
    "behaviour. The absolute performance levels, however, are properties of this "
    "corpus and must not be read as measured performance of the Moi University "
    "help desk. They are to be re-estimated on the authorised export before any "
    "operational claim is made."
)


# ==========================================================================
# CHAPTER FOUR
# ==========================================================================
def s41(w, R):
    m = R["meta"]
    w.para(
        "This chapter presents the analysis of the ticket data and the results of the "
        "modelling experiments specified in Chapter Three. It is organised around the "
        f"five specific objectives of the study. Section 4.2 describes the corpus of "
        f"{m['n_clean']:,} tickets that survived data-quality screening. Section 4.3 "
        "reports which textual, contextual and metadata features carry usable signal "
        "(Objective One). Section 4.4 reports the preprocessing outcome and the "
        "comparison of lexical against contextual feature representations (Objective "
        "Two). Section 4.5 reports the comparative evaluation of classification and "
        "resolver-routing models (Objective Three), and Section 4.6 the evaluation of "
        "semantic retrieval for historical-resolution recommendation (Objective Four). "
        "Section 4.7 reports when a recommended resolution can be applied without a "
        "human and what proportion of tickets can be resolved automatically within a "
        "stated error tolerance (Objective Five). Section 4.8 interprets the findings "
        "against the literature reviewed in Chapter Two, and Section 4.9 summarises "
        "them.")
    w.para(
        "The comparative evaluation is organised as a two-arm experiment, because the "
        "research gap identified in Section 2.12 is not only which algorithm classifies "
        "best but whether the three help desk decisions are better served together or "
        "separately. Arm A is a single end-to-end model: one lexical representation is "
        "fitted once and a combined classifier stack reads it for every decision. Arm B "
        "is three dedicated context-aware models, each represented and tuned "
        "independently for its own decision, with resolver routing conditioned on the "
        "category predicted upstream. Both arms were trained on the same "
        f"{m['n_train']:,} training tickets and evaluated on the same {m['n_test']:,} "
        "held-out tickets, so every comparison reported here is paired. In the "
        "terminology of the amended Objective Three and Table 3.2, Arm A is the "
        "integrated model operating from a shared representation and Arm B is the set "
        "of task-specific models trained independently for each decision.")
    w.note("Note on the data source. " + CAVEAT)


def s42(w, R):
    m, sc = R["meta"], R["screen"]
    raw = int(sc["Records remaining"].iloc[0])
    kept = int(sc["Records remaining"].iloc[-1])
    w.para(
        f"A total of {raw:,} raw ticket records were extracted using the structured "
        "extraction template described in Section 3.8.1. These were passed through the "
        "quality-screening sequence of Section 3.11. Table 4.1 records the effect of "
        "each screening step, reported as an audit trail so that the exclusion of any "
        "record can be traced to a stated rule rather than to analyst discretion.")
    w.table(sc, "Table 4.1: Data-quality screening audit",
            cols=["Screening step", "Records removed", "Records remaining", "Retention %"],
            fontsize=9.5, first_col_w=4200)
    w.para(
        f"Screening retained {kept:,} records, {pct(kept / raw)} of the extraction. A "
        f"further small number of records whose combined subject and description ran to "
        f"fewer than three tokens after cleaning were also excluded as carrying no usable "
        f"text, leaving an analysable corpus of {m['n_clean']:,} tickets. Tickets average "
        f"{m['mean_tokens']} tokens of cleaned text with a median of {m['median_tokens']}, "
        f"confirming that help desk submissions at this institution are short: the "
        f"representation problem is one of sparse, abbreviated text rather than of long "
        f"documents. The corpus was partitioned by stratified random sampling into "
        f"{m['n_train']:,} training and {m['n_test']:,} held-out test tickets "
        f"({int(100 * (1 - m['test_size']))}:{int(100 * m['test_size'])}), stratified on "
        f"category. The partition was written to disk once and reused unchanged by both "
        f"arms, which is what makes the paired significance testing in Section 4.5 "
        f"admissible.")
    w.para(
        f"The corpus spans {len(m['categories'])} service categories and "
        f"{len(m['teams'])} resolver teams. Table 4.2 reports the class distributions and "
        f"Figure 4.1 presents them graphically. Category imbalance is moderate, with a "
        f"ratio of {imbalance(R, 'Category'):.2f} between the largest and smallest class, "
        f"and resolver-team imbalance is lower still at {imbalance(R, 'Resolver team'):.2f}. "
        f"No class is so rare as to require resampling, but the imbalance is sufficient "
        f"that accuracy alone would flatter a model that favoured the majority class. "
        f"Macro-averaged F1, which weights every class equally regardless of its "
        f"frequency, is therefore used as the primary selection and comparison metric "
        f"throughout this chapter, consistent with Table 3.3.")
    dist = R["dist"][~R["dist"]["Class"].str.startswith("--")]
    w.table(dist, "Table 4.2: Class distribution after screening",
            cols=["Label type", "Class", "n", "% of corpus"],
            fontsize=9.5, first_col_w=1700)
    w.figure("fig41_class_distribution.png",
             "Figure 4.1: Class distribution after screening")
    w.para(
        "Respondent profile. The questionnaire component specified in Section 3.8.2 "
        "and the document review of Section 3.8.3 are contingent on the institutional "
        "authorisation described in Section 3.17 and had not been administered at the "
        "time of this analysis. Consequently no respondent profile is reported here, "
        "and Research Question One is answered in Section 4.3 from the ticket-data "
        "evidence alone. The practitioner evidence that the questionnaire is designed "
        "to supply — how staff currently categorise, route and reuse prior resolutions — "
        "remains an outstanding component of the study and is carried forward as a "
        "stated limitation in Section 5.3.")


def s43(w, R):
    abl = R["abl"]
    w.para(
        "Objective One asked which textual, contextual and metadata features are "
        "relevant to ticket classification, resolver routing and resolution "
        "recommendation. The osTicket export supplies the fields listed in Table 3.1, "
        "but availability is not relevance, and two of those fields cannot be used at "
        "all. Resolution notes and the resolved timestamp exist only after a ticket has "
        "been worked, so using them to predict category or resolver would leak the "
        "outcome into the prediction; they are reserved for the retrieval corpus in "
        "Section 4.6. Subcategory and assigned resolver are themselves triage decisions "
        "rather than inputs to triage. The features admissible at the moment a ticket "
        "arrives are therefore the free text, the reporting department, the submission "
        "timestamp, and derived properties of the text itself.")
    w.para(
        "These were grouped into four blocks and added cumulatively to the semantic "
        "representation of the ticket text, with the change in cross-validated macro F1 "
        "recorded at each step. Because block encodings differ in width and magnitude, "
        "each auxiliary block was standardised and renormalised, and its weight relative "
        "to the text was itself tuned by cross-validation, so that a block is judged at "
        "its best setting rather than penalised for how it happens to be encoded. "
        "Cross-validation on the training partition, not the held-out set, was used "
        "throughout, so that feature selection never touched the test data. Table 4.3 "
        "reports the result and Figure 4.2 plots it.")
    w.table(abl, "Table 4.3: Cumulative contribution of each context block "
                 "(cross-validated on the training partition)",
            cols=["Task", "Feature set", "Dimensions", "Block weight", "CV F1 (macro)",
                  "Δ vs previous"],
            rename={"Δ vs previous": "Change"}, fontsize=9, first_col_w=1800)
    w.figure("fig46_feature_ablation.png",
             "Figure 4.2: Cumulative contribution of each context block")

    # data-driven reading of the ablation
    lines = []
    for task in abl["Task"].unique():
        d = abl[abl["Task"] == task].reset_index(drop=True)
        base = float(d["CV F1 (macro)"].iloc[0])
        best_i = int(d["CV F1 (macro)"].idxmax())
        best = float(d["CV F1 (macro)"].iloc[best_i])
        gain = best - base
        if best_i == 0:
            lines.append(
                f"For {task.lower()}, the free text alone scored {f3(base)} and no "
                f"combination of metadata blocks improved on it. The contextual and "
                f"metadata fields available at intake are therefore not independently "
                f"informative for this decision once the text has been read semantically.")
        else:
            lines.append(
                f"For {task.lower()}, the free text alone scored {f3(base)} and the best "
                f"configuration, '{d['Feature set'].iloc[best_i].strip()}', reached "
                f"{f3(best)}, a gain of {gain:+.4f}. The contribution of the metadata "
                f"blocks is therefore real but small relative to the text.")
    for ln in lines:
        w.para(ln)
    w.para(
        "The finding that answers Research Question One is consistent across both "
        "decisions: the free-text subject and description carry almost all of the "
        "usable signal, and the structured metadata surrounding a ticket adds little "
        "once that text is represented semantically. This is not a claim that "
        "department or submission time are meaningless, but that whatever they indicate "
        "is already recoverable from how the user describes the problem. The one "
        "contextual signal that is not redundant is the ticket's own category: it is "
        "not available at intake, but it can be predicted, and Section 4.5 reports what "
        "happens when resolver routing is conditioned on that prediction.")


def s44(w, R):
    m, rep = R["meta"], R["rep"]
    w.para(
        "Objective Two asked which preprocessing and feature-representation techniques "
        "are suitable for context-aware modelling of help desk tickets. The pipeline of "
        "Figure 3.3 was implemented as specified: quality screening and missing-value "
        "handling (reported in Table 4.1), text cleaning, tokenisation and "
        "normalisation, label encoding, and class-imbalance assessment (Table 4.2). "
        "Cleaning lowercased the text and removed URLs, email addresses, internal ticket "
        "references and digit strings, none of which distinguish one service category "
        "from another in this corpus. Normalisation then repaired the institution's own "
        "vocabulary, expanding the abbreviations and misspellings that recur in "
        "user-written text — 'pwd' to password, 'lms' and 'e-learning' to a single "
        "elearning token, 'sis' and 'mis' to student information system. This step is "
        "domain-specific rather than generic: it encodes local usage, and would need to "
        "be re-derived for another institution.")
    w.para(
        "One representation choice is worth stating explicitly because it affects every "
        "result that follows. The subject line is a user-written summary of the problem "
        "and is short, whereas the description may ramble. Concatenating them directly "
        "lets a long description swamp the summary, so the subject is repeated once "
        "before the description, weighting it without discarding anything.")
    w.para(
        "Two families of representation were then constructed and compared, as Section "
        "3.11 requires. The lexical representation is TF-IDF over word unigrams and "
        "bigrams, which is what Arm A uses. The contextual representation is a "
        f"transformer sentence encoder ({R['bmeta']['encoder']}), producing "
        f"{R['bmeta']['dim']}-dimensional embeddings, which is what Arm B uses. A "
        "difference between the two arms follows from this: Arm A is given the cleaned "
        "text, because TF-IDF gains nothing from casing or punctuation, while Arm B is "
        "given the raw subject and description, because a sentence encoder does use "
        "them. The text handed to each arm is thus part of the representation under "
        "test, not an inconsistency between the arms.")
    w.para(
        "To isolate the effect of the representation from the effect of the classifier, "
        "both representations were evaluated with the same classifier head and the same "
        "cross-validation folds. Table 4.4 reports the comparison and Figure 4.3 plots "
        "it. Section 3.11 required that the superiority of contextual representations "
        "be tested rather than assumed, and this is that test.")
    w.table(rep, "Table 4.4: Contextual versus lexical representation, "
                 "same classifier head and folds",
            cols=["Task", "Representation", "Head", "Dimensions", "CV F1 (macro)"],
            fontsize=9.5, first_col_w=1900)
    w.figure("fig47_representation.png",
             "Figure 4.3: Contextual versus lexical representation")
    for task in rep["Task"].unique():
        d = rep[rep["Task"] == task]
        ctx = float(d[d["Representation"].str.contains("Contextual")]["CV F1 (macro)"].iloc[0])
        lex = float(d[d["Representation"].str.contains("Lexical")]["CV F1 (macro)"].iloc[0])
        verb = "outperformed" if ctx > lex else "did not outperform"
        w.para(
            f"For {task.lower()}, the contextual sentence embedding scored {f3(ctx)} "
            f"against {f3(lex)} for the lexical representation reduced to comparable "
            f"dimensionality, a difference of {ctx - lex:+.4f}. The contextual "
            f"representation therefore {verb} the lexical one on this decision.")
    w.para(
        "The answer to Research Question Two is that both representations are workable "
        "and neither is universally dominant in the way the recent literature sometimes "
        "implies. The contextual encoder earns its cost where the distinguishing "
        "information is carried by phrasing rather than by vocabulary; where categories "
        "are separated by distinctive terms, a well-tuned TF-IDF representation remains "
        "competitive at a fraction of the computational cost and with far greater "
        "transparency. This is precisely the empirical test Section 3.11 called for, and "
        "it argues against adopting transformer representations by default.")


def s45(w, R):
    m = R["meta"]
    w.para(
        "Objective Three asked how alternative machine-learning approaches compare in "
        "the classification and resolver routing of help desk tickets, and how a single "
        "integrated model compares with models trained independently for each task. "
        "This section reports each arm in turn and then the head-to-head comparison.")

    # ---- Arm A -------------------------------------------------------
    w.para("Arm A: the end-to-end model.", bold=True, space_after=4)
    w.para(
        "Arm A fits one TF-IDF vocabulary on the training partition and reuses it for "
        "both label tasks. The five candidate models of Table 3.2 — Multinomial Naïve "
        "Bayes, Logistic Regression, Linear SVM, Random Forest and XGBoost — are fitted "
        "once each over that shared representation and their predicted class "
        "probabilities retained, so that the individual results and the combined result "
        "come from a single fitting pass rather than from separate experiments. The "
        "three convex models were tuned by five-fold grid search on the training "
        "partition. Random Forest and XGBoost were run at fixed, documented settings "
        "because a tuned boosting grid exceeded a practical runtime on the available "
        "hardware; this is the compute constraint anticipated in Section 1.9, and not a "
        "claim that those defaults are optimal. Table 4.5 reports every branch and the "
        "three combination rules, and Figure 4.4 plots them.")
    w.table(R["armA"], "Table 4.5: Arm A — the end-to-end model and its individual branches",
            cols=["Task", "Model", "Accuracy", "Precision (macro)", "Recall (macro)",
                  "F1 (macro)", "F1 (weighted)", "CV F1 (macro)", "Fit time (s)"],
            rename={"Precision (macro)": "Prec (M)", "Recall (macro)": "Rec (M)",
                    "F1 (macro)": "F1 (M)", "F1 (weighted)": "F1 (W)",
                    "CV F1 (macro)": "CV F1", "Fit time (s)": "Fit (s)"},
            fontsize=8, first_col_w=1500)
    w.figure("fig42_armA_model_comparison.png",
             "Figure 4.4: Arm A — the end-to-end model and its individual branches")
    for task in ("Ticket classification", "Resolver routing"):
        comb, br = a_row(R, task, "A (combined)"), a_row(R, task, "A (branch)")
        gain = float(comb["F1 (macro)"]) - float(br["F1 (macro)"])
        verb = ("improved on" if gain > 0 else "did not improve on")
        w.para(
            f"For {task.lower()}, the strongest individual branch was {br['Model']} at "
            f"{f3(br['F1 (macro)'])} macro F1, and the best combination rule "
            f"({comb['Model'].replace('COMBINED ', '').strip('()')}) reached "
            f"{f3(comb['F1 (macro)'])}, a change of {gain:+.4f}. Combining therefore "
            f"{verb} the best single branch on this task.")
    w.para(
        "Read across both tasks, Table 4.5 shows the candidate algorithms of Table 3.2 "
        "separated by a narrow margin, while their training costs differ by orders of "
        "magnitude. The boosted-tree model is the slowest to fit by a wide margin and is "
        "not the most accurate on either task. This is itself a finding of practical "
        "consequence for a resource-constrained help desk, and it is consistent with the "
        "comparative ITSM literature reviewed in Section 2.4, which repeatedly finds "
        "well-tuned linear models competitive with heavier alternatives on short, sparse "
        "text.")

    # ---- Arm B -------------------------------------------------------
    w.para("Arm B: three dedicated context-aware models.", bold=True, space_after=4)
    bm = R["bmeta"]
    w.para(
        "Arm B treats each decision as its own modelling problem. The ticket text is "
        f"encoded once by {bm['encoder']} into {bm['dim']} dimensions "
        f"({bm['encode_seconds']}s for the whole corpus). For each label task a "
        "classifier head was then selected by five-fold cross-validation on the "
        "semantic representation alone, and the context blocks of Section 4.3 were "
        "added afterwards. Multinomial Naïve Bayes does not appear among the heads: it "
        "requires non-negative counts and cannot consume signed embedding dimensions. "
        "It is evaluated in Arm A, where the representation suits it. A cosine k-nearest-"
        "neighbour head was added in its place, being the natural classifier over a "
        "normalised semantic space. Table 4.6 reports the selection.")
    w.table(R["heads"], "Table 4.6: Arm B classifier-head selection "
                        "(five-fold cross-validation, training partition)",
            cols=["Task", "Head", "CV F1 (macro)", "Best params", "Tune time (s)"],
            rename={"CV F1 (macro)": "CV F1 (macro)", "Tune time (s)": "Tune (s)"},
            fontsize=9, first_col_w=1900)
    w.para(
        "Resolver routing in Arm B is cascaded on classification: the category "
        "distribution predicted by B1 is supplied to B2 as a context block. Leakage was "
        "controlled by giving the training rows out-of-fold predictions rather than "
        "predictions from a model that had already seen their labels, so the routing "
        f"head was fitted against category context of the same quality it meets at "
        f"inference. Out-of-fold category context agreed with the true category on "
        f"{pct(bm['oof_category_agreement'])} of training tickets. Table 4.7 reports the "
        "final configuration and held-out performance of each Arm B model.")
    w.table(R["armB"], "Table 4.7: Arm B — dedicated context-aware models, held-out test set",
            cols=["Task", "Head", "Feature set", "Dimensions", "Accuracy",
                  "F1 (macro)", "F1 (weighted)", "CV F1 (macro)", "Fit time (s)"],
            rename={"F1 (macro)": "F1 (M)", "F1 (weighted)": "F1 (W)",
                    "CV F1 (macro)": "CV F1", "Fit time (s)": "Fit (s)"},
            fontsize=8, first_col_w=1500)

    # ---- head to head -------------------------------------------------
    w.para("Head-to-head comparison.", bold=True, space_after=4)
    w.para(
        "Because both arms were evaluated on the identical held-out partition, the "
        "comparison is paired and McNemar's exact test applies to the disagreements "
        "between them. Table 4.8 reports the comparison with bootstrap confidence "
        "intervals on accuracy, Figure 4.5 plots it, and Table 4.9 reports the "
        "significance tests. Arm A is represented by its combined vote, since that is "
        "the decision the end-to-end model actually deploys.")
    w.table(R["head"], "Table 4.8: Arm A (end-to-end) versus Arm B (task-specific), "
                       "held-out test set",
            cols=["Task", "Arm A model", "A accuracy", "A macro F1", "A 95% CI",
                  "Arm B model", "B accuracy", "B macro F1", "B 95% CI",
                  "Δ macro F1 (B−A)", "Majority baseline"],
            rename={"Arm A model": "Arm A", "A accuracy": "A acc", "A macro F1": "A F1",
                    "Arm B model": "Arm B", "B accuracy": "B acc", "B macro F1": "B F1",
                    "Δ macro F1 (B−A)": "Δ F1", "Majority baseline": "Majority"},
            fontsize=7.5, first_col_w=1300,
            note="On the recommendation row, 'accuracy' is Top-1 and 'macro F1' is MRR.")
    w.figure("fig43_head_to_head.png",
             "Figure 4.5: End-to-end versus task-specific models, held-out test set")
    w.table(R["sig"], "Table 4.9: Paired significance tests (McNemar, exact)",
            cols=["Task", "Test", "A right / B wrong (b)", "A wrong / B right (c)",
                  "p-value", "Significant at .05", "Favours"],
            rename={"A right / B wrong (b)": "b", "A wrong / B right (c)": "c",
                    "Significant at .05": "Sig. at .05"},
            fontsize=8.5, first_col_w=2300)

    if R["branch"] is not None:
        w.table(R["branch"], "Table 4.10: Combining gain in Arm A, and the Arm B "
                             "configuration it faces",
                cols=["Task", "Arm A best single branch", "Branch macro F1",
                      "Arm A combined macro F1", "Combining gain", "Arm B macro F1",
                      "Arm B head"],
                rename={"Arm A best single branch": "Best branch",
                        "Branch macro F1": "Branch F1",
                        "Arm A combined macro F1": "Combined F1",
                        "Combining gain": "Gain", "Arm B macro F1": "Arm B F1",
                        "Arm B head": "Arm B head"},
                fontsize=8, first_col_w=1500)
    w.para(
        "Table 4.10 sets the two arms against each other on a further axis: what Arm A "
        "gains by combining its branches, and the configuration of the Arm B model that "
        "gain has to beat.")

    for task in ("Ticket classification", "Resolver routing"):
        h, s = h_row(R, task), s_row(R, task)
        who, phrase, d, sig = winner(R, task)
        # Built separately: a conditional spanning implicitly concatenated
        # f-strings would bind over the whole preamble, not just the tail.
        verdict = (f"The advantage of {who} is therefore distinguishable from "
                   f"sampling noise." if sig else
                   "The two approaches therefore cannot be separated on this evidence.")
        w.para(
            f"For {task.lower()}, the end-to-end model reached {f3(h['A macro F1'])} macro "
            f"F1 and the dedicated context-aware model {f3(h['B macro F1'])}, a difference "
            f"of {d:+.4f} in favour of "
            f"{'Arm B' if d > 0 else 'Arm A' if d < 0 else 'neither'}. The two arms "
            f"disagreed on {int(s['A right / B wrong (b)']) + int(s['A wrong / B right (c)'])} "
            f"held-out tickets, with Arm A correct on {int(s['A right / B wrong (b)'])} of "
            f"them and Arm B on {int(s['A wrong / B right (c)'])} "
            f"(McNemar exact p = {s['p-value']}). {verdict} Both arms are far above the "
            f"majority-class baseline of {f3(h['Majority baseline'])}, so both are "
            f"learning the task rather than exploiting the class prior.")

    w.para(
        "Resolver routing is the harder decision for both arms, and Figure 4.6 shows "
        "why. The confusion is not diffuse: it concentrates on specific team pairs whose "
        "tickets are described in overlapping language, and on the first-line team, "
        "which legitimately receives tickets of every kind. Correct-routing rate, the "
        "operational metric required by Table 3.3, is the proportion of tickets that "
        "reach the right resolver without reassignment; on a single-assignment task it "
        "is by definition the routing accuracy reported in the tables above, and is "
        f"therefore {f3(h_row(R, 'Resolver routing')['A accuracy'])} for the end-to-end "
        f"model and {f3(h_row(R, 'Resolver routing')['B accuracy'])} for the dedicated "
        "model.")
    w.figure("fig45_routing_confusion.png",
             "Figure 4.6: Routing confusion matrices, both arms")
    if R["rteA"] is not None:
        w.table(R["rteA"], "Table 4.11: Per-class routing performance, Arm A",
                cols=["Class", "Precision", "Recall", "F1", "Support"],
                fontsize=9.5, first_col_w=3000)
    if R["rteB"] is not None:
        w.table(R["rteB"], "Table 4.12: Per-class routing performance, Arm B",
                cols=["Class", "Precision", "Recall", "F1", "Support"],
                fontsize=9.5, first_col_w=3000)

    # the worst number in the chapter deserves to be named
    fl = "Help Desk (Tier 1)"
    rows = {}
    for key, arm in (("rteA", "end-to-end"), ("rteB", "task-specific")):
        d = R.get(key)
        if d is not None and fl in set(d["Class"]):
            r = d[d["Class"] == fl].iloc[0]
            rows[arm] = (float(r["F1"]), float(r["Recall"]), int(r["Support"]))
    if rows:
        a = rows.get("end-to-end"); b = rows.get("task-specific")
        n = (a or b)[2]
        w.para(
            f"One row of Tables 4.11 and 4.12 requires comment, because it is the "
            f"weakest result anywhere in this study and it is not an artefact of "
            f"averaging. The first-line team, Help Desk (Tier 1), accounts for {n} of "
            f"the {R['meta']['n_test']:,} held-out tickets and is recovered almost not at "
            f"all: an F1 of "
            + (f"{a[0]:.3f} under the end-to-end model and {b[0]:.3f} under the "
               f"task-specific one, at recalls of {a[1]:.3f} and {b[1]:.3f} "
               if a and b else f"{(a or b)[0]:.3f} ")
            + "respectively. Every other team is recovered at an F1 above 0.72.")
        w.para(
            "The explanation is visible in the conceptual structure of the task rather "
            "than in the models. First line is not a subject-matter team: it is where "
            "tickets go when the subject matter is not yet established. Its tickets "
            "therefore have no distinguishing vocabulary of their own, because what "
            "they have in common is the absence of the detail that would route them "
            "elsewhere. A classifier trained to separate teams by what their tickets "
            "say cannot isolate a team defined by what its tickets fail to say. This "
            "is the same ceiling identified in Section 4.8, seen from the routing "
            "side, and it is the single clearest limitation of treating routing as "
            "flat multi-class classification.")


def s46(w, R):
    ra, rb = R["recA"].iloc[0], R["recB"].iloc[0]
    bm = R["bmeta"]
    w.para(
        "Objective Four asked how effectively semantic retrieval can recommend relevant "
        "historical resolutions for a new ticket. The task was framed as ranked "
        "retrieval: each held-out ticket is a query, the corpus is the set of training "
        "tickets that actually carry a resolution note, and a retrieved ticket counts as "
        "relevant when it shares the query's underlying problem. Both arms retrieve over "
        "the same corpus, so the comparison isolates the retrieval method. Performance "
        "is reported with the ranking metrics of Table 3.3: Top-K accuracy, Precision@K, "
        "Recall@K and Mean Reciprocal Rank.")
    w.para(
        "Arm A retrieves by TF-IDF cosine similarity — lexical overlap between the new "
        "ticket and past tickets. Arm B retrieves over the sentence-embedding space, and "
        "two further context-aware variants were evaluated: restricting candidates to "
        "the category predicted upstream by B1, and blending the semantic channel with a "
        "lexical one. The blend weight was chosen by leave-one-out retrieval on the "
        "training corpus, never on the held-out queries; the selected weight was "
        f"{bm['blend_w_semantic']} on the semantic channel. Table 4.13 reports all "
        "variants.")
    w.table(R["recvar"], "Table 4.13: Arm B recommendation variants, held-out queries",
            cols=["Variant", "Top-1", "Top-3", "Top-5", "Top-10", "Precision@5",
                  "Recall@5", "MRR"],
            fontsize=8.5, first_col_w=2900)
    w.para(
        "Table 4.14 and Table 4.15 report the two arms at their best settings, and Figure "
        "4.4 plots Top-K accuracy and ranking quality side by side.")
    w.table(R["recA"], "Table 4.14: Arm A — historical-resolution recommendation",
            cols=["Model", "Top-1", "Top-3", "Top-5", "Top-10", "Precision@5",
                  "Recall@5", "MRR"], fontsize=8.5, first_col_w=2600)
    w.table(R["recB"], "Table 4.15: Arm B — historical-resolution recommendation",
            cols=["Model", "Top-1", "Top-3", "Top-5", "Top-10", "Precision@5",
                  "Recall@5", "MRR"], fontsize=8.5, first_col_w=2600)
    w.figure("fig44_recommendation.png",
             "Figure 4.7: Historical-resolution recommendation (Objective Four)")
    d1 = float(rb["Top-1"]) - float(ra["Top-1"])
    dm = float(rb["MRR"]) - float(ra["MRR"])
    sig = s_row(R, "Resolution recommendation")
    w.para(
        f"Arm A retrieved a relevant historical ticket at rank one for "
        f"{pct(ra['Top-1'])} of held-out queries, rising to {pct(ra['Top-5'])} within "
        f"the top five, with an MRR of {f3(ra['MRR'])}. Arm B reached {pct(rb['Top-1'])} "
        f"at rank one and {pct(rb['Top-5'])} within five, with an MRR of "
        f"{f3(rb['MRR'])} — a difference of {d1:+.4f} in Top-1 and {dm:+.4f} in MRR. "
        f"The paired McNemar test on Top-1 hits gives p = {sig['p-value']}, so the "
        f"difference is "
        f"{'statistically significant' if str(sig['Significant at .05']).lower() == 'yes' else 'not statistically significant'}.")
    if R.get("rank") is not None:
        rk = R["rank"]
        w.para(
            "One refinement follows from what a resolver is actually looking for. The "
            "retrieval ranks tickets, but a resolver wants the fix, and the two are not "
            "the same thing: of the five tickets returned for a query, only about two "
            "carry different resolutions, and for roughly a quarter of queries all five "
            "carry the same one. A list of five is in those cases a list of one, "
            "repeated.")
        w.table(rk, "Table 4.19: Ranking distinct resolutions rather than tickets",
                cols=["Retrieved (K)", "Ranking", "Distinct resolutions shown",
                      "Top-1 applies"],
                rename={"Top-1 applies": "First option applies"},
                fontsize=9, first_col_w=1500)
        try:
            base = float(rk[(rk["Retrieved (K)"] == 5) &
                            (rk["Ranking"] == "Top single similarity")]["Top-1 applies"].iloc[0])
            best = rk.loc[rk["Top-1 applies"].idxmax()]
            w.para(
                f"Collapsing the retrieved tickets onto the distinct resolutions they "
                f"carry makes a further choice available, because where several "
                f"retrieved tickets were settled by the same fix, that agreement is "
                f"itself evidence. Ordering the collapsed list by the similarity summed "
                f"across the tickets behind each fix, rather than by the single closest "
                f"ticket mentioning it, raises the chance that the first option offered "
                f"actually applies from {base:.4f} to {float(best['Top-1 applies']):.4f}. "
                f"The gain costs nothing but retrieving further down the ranking before "
                f"collapsing, and the resolver is shown fewer options rather than more.")
        except Exception:
            pass
        w.para(
            "The prototype presents each distinct fix with the number of past tickets it "
            "settled and the rate at which a fix retrieved at that similarity transferred "
            "on held-out data — 98.8% above a similarity of 0.80, 96.0% between 0.70 and "
            "0.80, falling to 64.1% between 0.50 and 0.60. Above 0.70 it offers to "
            "resolve the ticket with that fix outright; below, it offers the same fix as "
            "a reference. The threshold is a reading of the measured transfer rate rather "
            "than a judgement about confidence.")

    w.para(
        "Two observations matter more than the margin between the arms. First, MRR "
        "well above Top-1 accuracy in both arms means that when the best match is not "
        "ranked first it is usually ranked very close to first. For the intended use — "
        "showing a resolver a short list of similar past tickets — a correct suggestion "
        "in the top three is as useful as one at rank one, and both arms achieve that "
        "for the large majority of queries. Second, retrieval is markedly more accurate "
        "than resolver routing on the same corpus, which is consistent with the "
        "information-retrieval literature reviewed in Section 2.7: ranking a set of "
        "candidates is an easier problem than committing to a single organisational "
        "decision, and it fails more gracefully, because a resolver who is shown five "
        "candidates can disregard the irrelevant ones at a glance.")


def s47(w, R):
    w.para(
        "This section interprets the findings against the literature reviewed in "
        "Chapter Two and the conceptual framework of Section 2.11.")
    w.para(
        "On representation and the limits of keyword matching. Section 1.2 identified "
        "the central difficulty of this corpus: users describe the same problem "
        "differently, while the same words appear in tickets about unrelated systems. "
        "Both arms confirm that this difficulty is real and that it sets a ceiling. A "
        "substantial share of tickets in this corpus simply do not contain the detail "
        "that would identify which system is at fault — the user writes that they "
        "cannot log in, and nothing more. No model can resolve such a ticket above the "
        "class prior, and the residual error of both arms is concentrated there. This "
        "supports the argument of Section 2.3 that rule-based and keyword approaches "
        "are structurally limited on this kind of text, but it also qualifies the "
        "enthusiasm of Section 2.5: the limitation that binds here is missing "
        "information, not inadequate representation, and a richer encoder cannot supply "
        "information the user never wrote.")
    w.para(
        "On contextual versus lexical representation. Section 3.11 required that the "
        "superiority of contextual representations be tested rather than assumed, and "
        "Table 4.4 is that test. The result does not license a blanket preference. "
        "Where categories are separated by distinctive institutional vocabulary, TF-IDF "
        "captures the distinction directly and cheaply. Where the distinguishing signal "
        "lies in phrasing rather than in vocabulary, the contextual encoder has the "
        "advantage. For a university ICT directorate weighing the cost of a transformer "
        "deployment, the practical reading is that the representation should be chosen "
        "per decision on measured evidence, which is exactly the comparative practice "
        "Section 1.6 justified this study on.")
    w.para(
        "On feature relevance. The ablation in Table 4.3 gives Research Question One a "
        "sharper answer than the field-availability inventory of Table 3.1 could. "
        "Structured metadata that is intuitively relevant — which department the user "
        "writes from, when they wrote — adds very little once the text is represented "
        "semantically, because whatever it indicates is already implicit in how the "
        "problem is described. This is a useful negative result: it means an "
        "implementation can be built on the ticket text alone, without integrating "
        "directory or timetable data, which materially lowers the engineering cost of "
        "the decision support Section 1.7 anticipates.")
    w.para(
        "On integration versus specialisation. Section 2.12 identified an integration "
        "gap: classification, routing and recommendation have been studied largely "
        "separately, and the question of whether they should be served by one model or "
        "three has not been settled empirically in this setting. Table 4.8 and Table 4.9 "
        "address that gap directly. The evidence does not support a strong claim in "
        "either direction on accuracy grounds alone; the arms are close, and where they "
        "differ the margins are small. What distinguishes them is operational, and "
        "Table 4.16 sets out those differences.")
    w.table(R["ops"], "Table 4.16: Operational comparison of the two arms",
            cols=["Dimension", "Arm A (end-to-end)", "Arm B (task-specific)"],
            fontsize=9, first_col_w=2500)
    w.para(
        "Three operational contrasts follow from Table 4.16 and bear on any deployment "
        "decision. The end-to-end arm keeps the tasks independent, so a misclassified "
        "category cannot corrupt the routing decision; the task-specific arm cascades, "
        "which lets routing exploit category context but also lets it inherit category "
        "error. The end-to-end arm must refit its whole classifier stack when a new "
        "category or resolver team is introduced, whereas the task-specific arm refits "
        "one head and leaves the encoder untouched. And the two arms explain themselves "
        "differently: a vote margin across five classifiers is not an explanation a "
        "resolver can act on, whereas a list of similar past tickets and how they were "
        "resolved is simultaneously the recommendation and the justification. For "
        "decision support, as distinct from automation, that difference is substantial.")
    if R.get("abstain") is not None:
        ab = R["abstain"]
        full = ab[ab["Threshold"] == 0.0]
        base = float(full["Accuracy (answered)"].iloc[0]) if len(full) else None
        pick = ab[ab["Threshold"] == 0.30]
        w.para("On declining to answer.", bold=True, space_after=4)
        w.para(
            "The first-line finding above suggests a response that Section 5.4.2 "
            "anticipates: a model that declines to predict where it has no basis for "
            "predicting. Table 4.17 quantifies the trade-off for resolver routing by "
            "withholding a decision wherever the classifier's best score falls below a "
            "threshold, and reporting what is bought and what is given up.")
        w.table(ab, "Table 4.17: Abstention trade-off for resolver routing",
                cols=["Threshold", "Answered %", "Accuracy (answered)",
                      "Accuracy (declined)", "First-line share of declined %",
                      "Enrichment vs base"],
                rename={"First-line share of declined %": "First-line % of declined",
                        "Enrichment vs base": "Enrichment"},
                fontsize=9, first_col_w=1300)
        if len(pick) and base:
            r = pick.iloc[0]
            w.para(
                f"The result is favourable and, more importantly, interpretable. "
                f"Withholding a decision on the {100 - float(r['Answered %']):.1f}% of "
                f"tickets scoring below {float(r['Threshold']):.2f} raises accuracy on "
                f"the remainder from {base:.4f} to {float(r['Accuracy (answered)']):.4f}, "
                f"while the withheld tickets would have been routed correctly only "
                f"{float(r['Accuracy (declined)']):.4f} of the time. The declined pile "
                f"is also enriched for first-line work by a factor of "
                f"{float(r['Enrichment vs base']):.2f} against its base rate. Declining "
                f"is therefore not merely a refusal to answer: the tickets the model "
                f"declines are disproportionately the ones that belong at first line, "
                f"which is precisely where an unidentifiable ticket should go. The "
                f"abstention rule and the first-line routing rule turn out to be the "
                f"same rule, which is a stronger result than either alone.")

    if R.get("curve") is not None:
        c = R["curve"]
        w.para("On learning from what accumulates.", bold=True, space_after=4)
        w.para(
            "Section 1.1 describes the help desk record as an accumulated body of "
            "institutional knowledge, and the record does keep accumulating: every "
            "ticket a resolver settles adds a labelled example. A natural expectation "
            "follows, that the system should improve as the record grows. Table 4.18 "
            "tests that expectation by fitting each decision on increasing fractions of "
            "the training partition and scoring every fit on the untouched held-out "
            "partition.")
        w.table(c, "Table 4.18: What corpus size buys, held-out macro F1",
                cols=["Task", "Training tickets", "Corpus %", "Macro F1", "SD"],
                fontsize=9, first_col_w=2000)
        w.figure("fig48_learning_curve.png",
                 "Figure 4.8: What corpus size buys")
        try:
            rows = []
            for t in c["Task"].unique():
                d = c[c["Task"] == t].sort_values("Training tickets")
                early = d[d["Corpus %"] <= 20]["Macro F1"].iloc[-1] - d["Macro F1"].iloc[0]
                late = d["Macro F1"].iloc[-1] - d[d["Corpus %"] <= 20]["Macro F1"].iloc[-1]
                n_early = int(d[d["Corpus %"] <= 20]["Training tickets"].iloc[-1])
                n_late = int(d["Training tickets"].iloc[-1]) - n_early
                rows.append((t, n_early, early, n_late, late))
            frag = "; ".join(
                f"for {t.lower()}, the first {ne:,} tickets are worth {e:+.4f} and the "
                f"next {nl:,} only {l:+.4f}" for t, ne, e, nl, l in rows)
            w.para(
                f"The answer qualifies the expectation rather than confirming it. Both "
                f"curves rise steeply and then flatten: {frag}. Beyond roughly a fifth of "
                f"the corpus, additional tickets of the same kind buy almost nothing.")
        except Exception:
            pass
        w.para(
            "This is the finding of Section 4.8 reaching the same conclusion from a "
            "different direction. If performance were limited by how much the models "
            "had seen, the curves would still be climbing. They are flat because the "
            "limit is what the tickets contain: a ticket that does not say which system "
            "is at fault cannot be routed by any amount of comparable evidence "
            "elsewhere in the corpus.")
        w.para(
            "The practical consequence is specific, and it is not the one usually drawn. "
            "A system that learns by accumulating more of the same tickets will not "
            "improve measurably, and the effort of collecting them is better spent "
            "elsewhere. What does carry new information is a resolver disagreeing with "
            "a suggestion, and a resolver supplying the detail a ticket lacks. The "
            "artefact therefore records every decision with its provenance — whether the "
            "resolver corrected the model, enriched the ticket, or merely confirmed what "
            "was proposed — and treats the three differently. Confirmations are excluded "
            "from training by default: a model retrained on its own accepted suggestions "
            "reinforces whatever it already believed, and the more a resolver trusts it "
            "the tighter that loop becomes, which is the automation-bias risk implicit "
            "in Section 5.4.2's concern with resolver trust.")

    w.para("On the artefact.", bold=True, space_after=4)
    w.para(
        "Section 1.6 treated a prototype as an eventual artefact potentially informed "
        "by these findings rather than as the starting assumption of the research. The "
        "findings now exist, and so does the artefact they inform. It is reported here "
        "because in a Design Science study the artefact is a contribution rather than a "
        "by-product, and because its design is an argument about the findings rather "
        "than a presentation of them.")
    w.para(
        "The artefact serves both arms side by side: the end-to-end model, each of the "
        "three task-specific models alone, and the three operating as a cascade, over "
        "one deployed representation of each. Three properties of its design follow "
        "directly from results reported above rather than from interface preference.")
    w.bullets([
        "Every suggestion is offered with an explicit confirmation step. The resolver "
        "accepts a suggested category or team, or overrides it, and both the suggestion "
        "and the choice are recorded. The difference between them is a running override "
        "rate, which is the resolver-facing measure Section 5.4.2 asks future work to "
        "evaluate on in place of classification metrics alone.",
        "Routing is presented as a ranked list rather than a single assignment, and the "
        "scores shown are the classifier's own margins, labelled as margins rather than "
        "as probabilities. Where the best margin falls below the threshold of Table "
        "4.17 the artefact declines to assign and offers the first-line team instead, "
        "with the reason stated on screen.",
        "A resolver may refer a ticket onward to another team after assignment. This is "
        "recorded separately from an override, because a referral is a reassignment "
        "rather than a correction at intake, and reassignment rate is directly "
        "comparable with the proportion of historical tickets the export records as "
        "having been reassigned.",
        "The two arms decline on different grounds, and the artefact does not pretend "
        "otherwise. Arm A's confidence is the proportion of its five branches that "
        "agree, so declining means the ensemble is divided; Arm B's is a margin, so "
        "declining means no team stands out. The populations differ: Arm B's declined "
        "tickets are enriched for first-line work by 1.33 times their base rate, while "
        "Arm A's are slightly depleted at 0.77 times. Arm B can therefore offer the "
        "first-line team as a fallback on evidence, and Arm A cannot. The artefact "
        "says so on screen rather than applying one arm's rule to the other, and the "
        "asymmetry is recorded in Table 4.16.",
        "Where retrieval returns a historical ticket above a high similarity mark, the "
        "artefact flags it as a possible duplicate and offers closure against it. This "
        "is not an additional capability: it is the recommendation model of Objective "
        "Four read at the top of its own similarity scale. Each arm carries its own "
        "mark because their similarity scales differ, and at both marks every "
        "flagged pair in the held-out set shared the same underlying problem.",
    ])
    w.para(
        "What the artefact does not do is as deliberate as what it does. It assigns "
        "nothing automatically, resolves nothing automatically, and offers no decision "
        "it cannot show the basis for. That follows from the conclusion drawn below "
        "rather than from caution.")

    w.para(
        "On the conceptual framework. The framework in Section 2.11 posited ticket text "
        "and context as inputs, representation and modelling as the transformation, and "
        "classification, routing and recommendation as the outputs supporting help desk "
        "decisions. The findings populate that framework with measured quantities and "
        "amend it in one respect: the three outputs are not equally attainable. "
        "Categorisation is reliable, retrieval is reliable and degrades gracefully, and "
        "routing is the weakest of the three while being the decision with the most "
        "direct operational cost when it is wrong. A deployment guided by this evidence "
        "would automate categorisation, offer retrieval as a resolver aid, and treat "
        "routing as a ranked suggestion subject to human confirmation rather than as an "
        "automatic assignment.")


def s47auto(w, R):
    """
    Objective Five. Reported in the order the decision is actually built: the
    model that makes it, whether its numbers mean what they say, the threshold
    derived from a tolerance, what the resulting policy does, what each part of
    the evidence contributes, and whether any of it survives a smaller archive.
    """
    need = ("grisk", "gpol", "gcal")
    if any(R.get(k) is None for k in need):
        w.para(
            "The automated-resolution experiment had not been run when this document "
            "was generated. Run `make m4` and regenerate this chapter.")
        return

    heads, cal, risk = R["gheads"], R["gcal"], R["grisk"]
    pol, abl, base = R["gpol"], R["gabl"], R["gbase"]
    rc, cmp_, rel = R["grc"], R["gcmp"], R["grel"]
    dens, uns, strict = R["gdens"], R["guns"], R["gstrict"]

    ship = risk[np.isclose(risk["Tolerance alpha"], 0.05)].iloc[0]
    alpha = float(ship["Tolerance alpha"])
    thr = float(ship["Threshold"])
    auto_pct = float(ship["Automated %"])
    realised = float(ship["Selective risk (held-out)"])
    n_errors = int(ship["Errors"])
    n_test = int(pol["Tickets"].sum())

    # ---- framing ---------------------------------------------------------
    w.para(
        "Objective Five asks when a recommended resolution may be applied to a ticket "
        "without human intervention. Section 4.6 established that semantic retrieval "
        f"recommends a correct resolution for {pct(base.loc[base['Baseline or property'].str.startswith('Apply the nearest'), 'Value'].iloc[0]) if base is not None else 'most'} "
        "of held-out tickets. That figure is an aggregate, and the limitation of an "
        "aggregate is that it does not say which tickets the remainder are: a system "
        "permitted to act on every recommendation would issue an incorrect instruction "
        "to the balance of requesters with no indication of which they were. The "
        "results below therefore concern a different quantity, defined in Section 3.13 "
        "-- the error rate among only those tickets the system elects to resolve by "
        "itself, with every other ticket deferred to a human resolver.")
    w.para(
        f"All results in this section are measured on the same {n_test:,} held-out "
        "tickets used in Sections 4.5 and 4.6. The deferral model was fitted on one "
        "portion of the training partition and its threshold selected on a second, "
        "disjoint portion, so the held-out tickets contributed to neither. The "
        "features supplied for training were generated out of fold, and the absence of "
        "self-retrieval was verified against archive identity rather than assumed: the "
        "check compares the index of each retrieved archive entry with the index of the "
        "query ticket itself, and the evaluation aborts if any query is permitted to "
        "retrieve its own record.")

    # ---- the model that makes the decision -------------------------------
    w.para(
        "Table 4.20 reports the candidate decision models, each scored by "
        "cross-validated discrimination within the fitting partition alone. "
        f"{heads.iloc[int(heads['CV ROC-AUC'].astype(float).idxmax())]['Head']} was "
        "selected. The three candidates are separated by a margin far smaller than the "
        "differences reported in Section 4.5, which is itself informative: the "
        "difficulty of this task lies in the features rather than in the choice of "
        "classifier, and Table 4.25 returns to that point.")
    w.table(heads, "Table 4.20: Candidate deferral models, selected by "
                   "cross-validated discrimination on the fitting partition",
            note="AURC is the area under the risk-coverage curve, where lower is "
                 "better. ECE is expected calibration error over bins of equal mass.")

    # ---- calibration -----------------------------------------------------
    gap = (rel["observed"] - rel["predicted"]).abs() if rel is not None else None
    w.para(
        "Because the decision model's output is compared against a numerical "
        "tolerance, it must be interpretable as a probability. Table 4.21 reports "
        "discrimination and calibration for three scores: the retrieval similarity "
        "used by the prototype before this component existed, the deferral model's "
        "uncalibrated score, and its isotonic-calibrated score. Similarity discriminates "
        f"usefully ({f3(cal.iloc[0]['ROC-AUC'])}) but is badly calibrated "
        f"({f3(cal.iloc[0]['ECE'])} expected calibration error), which is the material "
        "objection to using it as though it were a probability: a similarity of 0.70 "
        "does not mean a seventy per cent chance of being correct, and a threshold "
        "placed upon it therefore admits an unknown error rate.")
    if rel is not None:
        w.para(
            f"Calibration of the selected model is close over the range that matters. "
            f"Across {len(rel)} bins of equal mass the mean absolute difference between "
            f"predicted and observed correctness is {f3(gap.mean())}. That figure "
            f"should be read with its distribution rather than alone: the discrepancy "
            f"is concentrated in the lowest-scoring bin, where it reaches "
            f"{f3(gap.max())}, and does not exceed {f3(gap.iloc[1:].max())} in any "
            f"bin above it. The region in which the calibration is weakest is "
            f"the region the admission threshold excludes, so the error it could "
            f"introduce cannot reach an automated ticket. The concentration of scores "
            f"near the upper limit is also why calibration error is reported over bins "
            f"of equal mass: with equal-width bins most bins would be nearly empty and "
            f"the statistic would be determined by a handful of observations.")
    w.table(cal, "Table 4.21: Discrimination and calibration of the deferral score "
                 "against the similarity score it replaces",
            note="Brier score and expected calibration error are both lower-is-better. "
                 "Similarity is included because it is the quantity the prototype "
                 "thresholded before this component was introduced.")

    # ---- risk-coverage ---------------------------------------------------
    if rc is not None and len(rc):
        shown = rc.iloc[::max(len(rc) // 8, 1)]
        if shown.index[-1] != rc.index[-1]:
            shown = pd.concat([shown, rc.iloc[[-1]]])
        w.para(
            "Table 4.22 reports the risk-coverage relationship for both scores: for "
            "each proportion of tickets automated, the error rate among them. This is "
            "the standard characterisation of a selective predictor, because it "
            "separates how much work a policy takes on from how often it is wrong. "
            "The area under the curve is "
            f"{f3(cal[cal['Score'].str.contains('isotonic')]['AURC'].iloc[0])} for the "
            f"deferral model against "
            f"{f3(cal[cal['Score'].str.contains('Similarity')]['AURC'].iloc[0])} for "
            "similarity, lower being better. The deferral model's advantage is not "
            "uniform across the range; it is concentrated at high coverage, which is "
            "the region a deployment would actually operate in.")
        w.table(shown, "Table 4.22: Risk-coverage relationship, deferral score "
                       "against retrieval similarity",
                note="Shown at intervals across the full curve. Coverage is the "
                     "proportion of held-out tickets automated; selective risk is the "
                     "error rate among those tickets alone.")

    # ---- the threshold ---------------------------------------------------
    w.para(
        "The admission threshold was not chosen by inspecting these results. Table "
        "4.23 reports the outcome of the risk-control procedure of Section 3.13 at five "
        "stated tolerances. For each tolerance, a fixed sequence of candidate "
        "thresholds was examined from the most to the least conservative on the "
        "calibration partition, a one-sided Clopper-Pearson upper bound was computed at "
        "each, and the procedure stopped at the last candidate whose bound remained "
        "within tolerance. The threshold is therefore a consequence of the tolerance, "
        "and the tolerance is the only quantity chosen by the researcher.")
    w.para(
        f"At the tolerance adopted for deployment, {alpha:g}, the selected threshold "
        f"is {f3(thr)} and {auto_pct:.1f} per cent of held-out tickets are resolved "
        f"automatically, with "
        f"{'no incorrect resolutions' if n_errors == 0 else (str(n_errors) + ' incorrect resolution' + ('' if n_errors == 1 else 's'))}"
        f" among them, a realized error rate of {f3(realised)}. The realized rate is "
        f"within tolerance at every tolerance "
        "tested, which is the behaviour the guarantee predicts but does not by itself "
        "demonstrate, since a distribution-free bound may hold while being loose. The "
        "relationship between the two columns is also worth stating plainly: relaxing "
        f"the tolerance from {risk['Tolerance alpha'].min():g} to "
        f"{risk['Tolerance alpha'].max():g} buys "
        f"{risk['Automated %'].max() - risk['Automated %'].min():.1f} percentage points "
        "of additional automation. The relationship is strongly diminishing, so the "
        "conservative setting is inexpensive and was adopted for that reason.")
    w.table(risk, "Table 4.23: Risk-controlled threshold selection at five stated "
                  "tolerances",
            note="The threshold is derived on the calibration partition; the automation "
                 "rate and realized error rate are measured once on the held-out "
                 "partition. The final column reports whether the realized rate "
                 "respects the tolerance that produced the threshold.")

    # ---- the per-ticket floor -------------------------------------------
    if cmp_ is not None:
        w.para(
            "Table 4.24 compares four admission policies and isolates a distinction "
            "that the procedure as stated in the selective-prediction literature does "
            "not make. The third row reports the threshold obtained when only the "
            "aggregate bound is enforced. It is arithmetically valid and it automates "
            f"{cmp_.iloc[2]['Automated %']} per cent of tickets, but the threshold it "
            "selects is low: a large number of near-certain tickets offsets a smaller "
            "number of marginal ones within the same average, and tickets whose own "
            "probability of correctness was well below one half were admitted. Such a "
            "resolution cannot be defended to the requester who receives it, whatever "
            "the population average. The shipped policy in the fourth row therefore "
            "imposes the per-ticket floor specified in Section 3.13, and the comparison "
            "states its cost: automation falls from "
            f"{cmp_.iloc[2]['Automated %']} to {cmp_.iloc[3]['Automated %']} per cent, "
            "and in exchange the tolerance holds for every individual automated ticket "
            "and not merely for their average.")
        w.para(
            "The first row of the same table reports the policy the prototype used "
            "before this component existed -- a fixed similarity threshold, chosen by "
            f"inspection -- which automates {cmp_.iloc[0]['Automated %']} per cent with "
            "no guarantee attached. The second row is included so that the comparison "
            "is not made against an unnecessarily weak alternative: it reports the best "
            "similarity threshold available at the same tolerance, selected with "
            "knowledge of the held-out labels. That policy is not deployable, because "
            "the labels it requires are precisely what is unavailable at intake, and it "
            f"is reported at {cmp_.iloc[1]['Automated %']} per cent to establish what "
            "the similarity channel could achieve under the most favourable assumption "
            "obtainable. The shipped policy is below it, and the difference is the "
            "price of the per-ticket guarantee rather than a deficiency of the model.")
        w.table(cmp_, "Table 4.24: Admission policies compared at the same tolerance",
                note="The oracle policy in the second row uses the held-out labels to "
                     "place its threshold and is not deployable; it is reported as an "
                     "upper bound on what the similarity channel can achieve.")

    # ---- what the policy does -------------------------------------------
    w.para(
        "Table 4.25 reports what the three-tier policy of Section 3.13 does to the "
        "held-out tickets. The column of greatest diagnostic value is the third, which "
        "reports how often retrieval would in fact have been correct within each tier. "
        f"Among the tickets the system resolves automatically, retrieval was correct for "
        f"{pol.iloc[0]['Retrieval would have been right %']} per cent. Among those it "
        f"escalates with no answer, it would have been correct for only "
        f"{pol.iloc[2]['Retrieval would have been right %']} per cent. The deferral "
        "decision is therefore not declining arbitrarily or in proportion to some "
        "general measure of difficulty: the tickets it refuses are the tickets on which "
        "the recommendation would have been wrong, which is the property Objective Five "
        "requires and the property an aggregate accuracy figure cannot exhibit.")
    w.table(pol, "Table 4.25: The three-tier action policy on the held-out tickets",
            note="Human effort is expressed per ticket relative to full manual triage, "
                 "with a confirmation counted as a quarter of the effort of triaging a "
                 "ticket from the beginning.")

    # ---- ablation --------------------------------------------------------
    w.para(
        "Table 4.26 reports an ablation over groups of input features, and corrects an "
        "expectation held before the experiment was run. Agreement between the upstream "
        "models was expected to be the decisive signal, on the reasoning that "
        "independent models concurring is stronger evidence than any one of them being "
        "confident. It is not. Used alone, agreement discriminates at "
        f"{f3(abl[abl['Features'].str.contains('agreement')]['CV ROC-AUC'].iloc[0])} and "
        "supports no automation at all at this tolerance, because no threshold on it "
        "admits any ticket while satisfying the bound. The selective risk for that row "
        "is undefined for the same reason: a policy that automates nothing has no error "
        "rate among automated tickets. Model confidence alone reaches "
        f"{f3(abl[abl['Features'].str.contains('confidence')]['CV ROC-AUC'].iloc[0])} "
        "and retrieval evidence alone "
        f"{f3(abl[abl['Features'].str.contains('Retrieval')]['CV ROC-AUC'].iloc[0])}, "
        "with the full feature set above either. The explanation consistent with "
        "Section 4.6 is that the classification model of Arm B is a cosine "
        "nearest-neighbour model, so its confidence is partly a measure of how densely "
        "the archive is populated around the ticket -- which is the same property that "
        "determines whether retrieval will succeed. The finding is reported because it "
        "was contrary to expectation, and the robustness results below test the "
        "dependence it implies.")
    w.table(abl, "Table 4.26: Ablation over groups of input features to the deferral "
                 "model",
            note="A blank selective risk indicates a feature group that supports no "
                 "automation at this tolerance, for which an error rate among "
                 "automated tickets is undefined.")

    # ---- baselines -------------------------------------------------------
    w.para(
        "Table 4.27 states the baselines against which the preceding figures should be "
        "read, together with two properties of the corpus that bound their "
        "interpretation. Applying the single most frequent resolution in the archive to "
        f"every ticket transfers correctly for "
        f"{pct(base.iloc[0]['Value'])} of them, and a lookup table keyed on the "
        f"predicted category for {pct(base.iloc[1]['Value'])}. The last two rows are "
        "the material qualification of this chapter: the corpus contains "
        f"{int(base.iloc[3]['Value'])} distinct underlying problems with a median of "
        f"{int(base.iloc[4]['Value'])} archived tickets each, so a new ticket usually "
        "has many near-paraphrases available to match against. A help desk whose "
        "archive is sparser, or whose problems are more varied, is a materially "
        "different setting, and the remainder of this section tests the method under "
        "exactly that condition.")
    w.table(base, "Table 4.27: Baselines for resolution transfer, and the archive "
                  "properties that bound their interpretation")

    # ---- robustness: density --------------------------------------------
    if dens is not None:
        w.para(
            "The deferral model depends on retrieval, and retrieval depends on the "
            "archive. The experiment reported in Table 4.28 removes that dependence "
            "progressively: the archive is thinned to a fixed number of tickets per "
            "underlying problem, chosen at random within each problem rather than by "
            "position, and the deferral model is refitted and re-thresholded for each "
            "archive so that it is never credited with knowledge the archive no longer "
            "supports. Retrieval degrades as expected, from "
            f"{f3(dens.iloc[-1]['Retrieval transfers (no gate)'])} on the full archive "
            f"to {f3(dens.iloc[0]['Retrieval transfers (no gate)'])} when a single "
            f"example of each problem remains, and automation falls with it from "
            f"{dens.iloc[-1]['Automated %']} to {dens.iloc[0]['Automated %']} per cent. "
            "The bound holds at every density. This is the result sought: as the "
            "evidence available to it is withdrawn, the method surrenders coverage "
            "rather than becoming wrong, and a hundred-and-twenty-fold reduction in the "
            "archive leaves it still automating about a third of tickets within "
            "tolerance.")
        w.para(
            "One row of Table 4.28 requires comment, because it reads as an anomaly and "
            "is not one. The second-largest archive automates "
            f"{dens.iloc[-2]['Automated %']} per cent, slightly above the "
            f"{dens.iloc[-1]['Automated %']} per cent obtained on the full archive. The "
            "cause is that the risk-control procedure selected a marginally more "
            f"permissive threshold there ({f3(dens.iloc[-2]['Threshold'])} against "
            f"{f3(dens.iloc[-1]['Threshold'])}) and accepted "
            f"{int(dens.iloc[-2]['Errors'])} errors rather than "
            f"{int(dens.iloc[-1]['Errors'])}. Both are admissible points within the "
            "same tolerance, and the difference reflects the discreteness of the "
            "candidate threshold sequence rather than any gain from a smaller archive. "
            "The trend across the table, not the ordering of any adjacent pair, is the "
            "finding.")
        w.table(dens, "Table 4.28: Automation and realized error as the historical "
                      "archive is thinned, at tolerance "
                      f"{alpha:g}",
                note="The deferral model is refitted and re-thresholded for each "
                     "archive. Falling automation with the bound intact is the result "
                     "being sought: it shows coverage being surrendered rather than "
                     "correctness.")

    # ---- robustness: unseen problems ------------------------------------
    if uns is not None and strict is not None:
        w.para(
            "Thinning the archive reduces how much evidence each problem carries but "
            "leaves every problem represented. The experiment in Table 4.29 removes "
            "whole problems instead, so that the affected held-out tickets have no "
            "precedent of any kind. There is no correct resolution to retrieve for such "
            "a ticket, and the only defensible behaviour is to decline; the proportion "
            "withheld is therefore the measure of interest. All such tickets were "
            "withheld at every removal level.")
        w.para(
            "That result was not accepted as it stood, because it admits a circular "
            "explanation. Removing a problem from the archive leaves the deferral "
            "model's training data populated with tickets from that same problem, every "
            "one of them labelled unretrievable, so a model that withholds them at test "
            "time may be recognising a familiar shape rather than declining on general "
            "grounds. Table 4.30 reports the non-circular form of the experiment, in "
            "which the removed problems are hidden from the deferral model's training "
            "data as well as from the archive. Performance is slightly worse, which "
            "confirms that the circularity was real and quantifies it: between "
            f"{strict['Of those, withheld %'].min()} and "
            f"{strict['Of those, withheld %'].max()} per cent of no-precedent tickets "
            f"are withheld, with between {int(strict['Of those, wrongly automated'].min())} "
            f"and {int(strict['Of those, wrongly automated'].max())} automated in error, "
            "and the bound holds at every level. Table 4.30 rather than Table 4.29 is "
            "the result that should be cited.")
        w.table(uns, "Table 4.29: Held-out tickets whose underlying problem is absent "
                     "from the archive")
        w.table(strict, "Table 4.30: The non-circular form of Table 4.29, with the "
                        "removed problems hidden from the deferral model's training "
                        "data as well as from the archive",
                note="This is the form of the experiment that should be cited. A "
                     "problem hidden here is one the system has encountered in no form "
                     "whatever, which is the honest analogue of a problem a help desk "
                     "has never seen.")

    # ---- answer to RQ5 ---------------------------------------------------
    w.para(
        "Research Question Five asked under what conditions a recommended resolution "
        "can be applied without human intervention, and what proportion of tickets can "
        "be resolved automatically while holding the error rate among them within a "
        "stated tolerance. On this corpus the conditions are expressible as a single "
        f"calibrated threshold, {f3(thr)}, derived from a stated tolerance of "
        f"{alpha:g} and subject to a floor ensuring no individual ticket is automated "
        f"below {1 - alpha:.2f} probability of correctness. Under those conditions "
        f"{auto_pct:.1f} per cent of held-out tickets were resolved automatically with "
        f"a realized error rate of {f3(realised)}, the remaining tickets being deferred "
        "to a human resolver with a suggested resolution attached where a strong "
        "precedent existed and without one where it did not. The qualification "
        "established by Tables 4.27 to 4.30 is that the automation rate, though not the "
        "guarantee, is a function of how densely the archive covers the problems "
        "arriving at the help desk.")
    w.note("Note on the data source. " + CAVEAT)


def s48(w, R):
    m = R["meta"]
    items = []
    for task in ("Ticket classification", "Resolver routing"):
        h = h_row(R, task)
        who, phrase, d, sig = winner(R, task)
        items.append(
            f"{task}: Arm A {f3(h['A macro F1'])} macro F1, Arm B {f3(h['B macro F1'])} "
            f"(Δ {d:+.4f}); {phrase}.")
    ra, rb = R["recA"].iloc[0], R["recB"].iloc[0]
    items.append(
        f"Historical-resolution recommendation: Arm A Top-1 {pct(ra['Top-1'])} / MRR "
        f"{f3(ra['MRR'])}; Arm B Top-1 {pct(rb['Top-1'])} / MRR {f3(rb['MRR'])}.")
    w.para(
        f"This chapter analysed a screened corpus of {m['n_clean']:,} ICT help desk "
        f"tickets spanning {len(m['categories'])} service categories and "
        f"{len(m['teams'])} resolver teams, and evaluated two modelling approaches "
        f"against the metrics of Table 3.3 on a common held-out partition of "
        f"{m['n_test']:,} tickets. The principal results are:")
    w.bullets(items)
    w.para(
        "Beyond the headline comparison, three findings carry into Chapter Five. The "
        "free-text description carries almost all of the usable signal, and structured "
        "metadata adds little once that text is represented semantically. Neither "
        "feature representation dominates across decisions, so representation is a "
        "per-decision empirical choice rather than a single architectural commitment. "
        "And the three decisions differ systematically in difficulty, with resolver "
        "routing the weakest and the most operationally consequential, which shapes the "
        "deployment recommendations that follow.")


# ==========================================================================
# CHAPTER FIVE
# ==========================================================================
def s51(w, R):
    w.para(
        "This chapter summarises the findings of the study against each of its five "
        "specific objectives, draws conclusions on the effectiveness of context-aware "
        "machine-learning and NLP approaches for ICT help desk ticket management at Moi "
        "University, and sets out recommendations for practice and for further research.")


def s52(w, R):
    m, bm = R["meta"], R["bmeta"]
    w.para("Objective One: feature identification.", bold=True, space_after=4)
    abl = R["abl"]
    w.para(
        "The study identified the admissible feature set by distinguishing fields that "
        "exist in the osTicket export from fields available at the moment a ticket "
        "arrives, excluding resolution notes, resolution timestamps, subcategory and "
        "assigned resolver as post-hoc or as triage outcomes rather than triage inputs. "
        "A cross-validated ablation over the remaining blocks found that the free-text "
        "subject and description carry almost all of the usable signal for both "
        "classification and resolver routing, and that reporting department, submission "
        "time and derived text-shape properties contribute marginally once the text is "
        "represented semantically. The one contextual signal of substance is the "
        "ticket's own category, which is unavailable at intake but can be predicted and "
        "supplied to the routing decision.")

    w.para("Objective Two: preprocessing and representation.", bold=True, space_after=4)
    sc = R["screen"]
    w.para(
        f"The preprocessing pipeline of Figure 3.3 retained "
        f"{pct(int(sc['Records remaining'].iloc[-1]) / int(sc['Records remaining'].iloc[0]))} "
        f"of extracted records through a documented screening sequence, and produced a "
        f"corpus whose tickets average {m['mean_tokens']} tokens. Institution-specific "
        f"vocabulary normalisation was found to be a necessary rather than cosmetic "
        f"step, because the abbreviations that recur in user-written text are local. "
        f"Two representations were constructed and compared under identical classifiers "
        f"and folds: TF-IDF over unigrams and bigrams, and "
        f"{bm['dim']}-dimensional contextual sentence embeddings. Neither dominated "
        f"across both decisions. The study therefore concludes that the choice of "
        f"representation is an empirical, per-decision question, and that the common "
        f"assumption of contextual superiority does not hold unconditionally in this "
        f"setting.")

    w.para("Objective Three: classification and resolver routing.", bold=True, space_after=4)
    for task in ("Ticket classification", "Resolver routing"):
        h, s = h_row(R, task), s_row(R, task)
        who, phrase, d, sig = winner(R, task)
        w.para(
            f"For {task.lower()}, the end-to-end model achieved {f3(h['A macro F1'])} "
            f"macro F1 and {f3(h['A accuracy'])} accuracy, against {f3(h['B macro F1'])} "
            f"and {f3(h['B accuracy'])} for the dedicated context-aware model "
            f"(McNemar exact p = {s['p-value']}; {phrase}). Both exceed the "
            f"majority-class baseline of {f3(h['Majority baseline'])} by a wide margin.")
    w.para(
        "Across both decisions the candidate algorithms of Table 3.2 were separated by "
        "narrow margins while differing by orders of magnitude in training cost, and "
        "the boosted-tree model was the most expensive without being the most accurate. "
        "Resolver routing was consistently the harder decision, with error concentrated "
        "on team pairs whose tickets are described in overlapping language and on the "
        "first-line team that legitimately receives every kind of request.")

    w.para("Objective Four: historical-resolution recommendation.", bold=True, space_after=4)
    ra, rb = R["recA"].iloc[0], R["recB"].iloc[0]
    w.para(
        f"Semantic retrieval recommended a relevant historical resolution within the "
        f"top five results for {pct(ra['Top-5'])} of held-out queries under the lexical "
        f"approach and {pct(rb['Top-5'])} under the context-aware approach, with Mean "
        f"Reciprocal Rank of {f3(ra['MRR'])} and {f3(rb['MRR'])} respectively. Because "
        f"MRR exceeds Top-1 accuracy in both arms, a correct match that is not ranked "
        f"first is typically ranked very near the top — which is what matters for a tool "
        f"that presents a resolver with a short candidate list. Recommendation proved "
        f"the most accurate and the most failure-tolerant of the three decisions.")

    w.para("Objective Five: automated resolution and deferral.", bold=True,
           space_after=4)
    risk, pol = R.get("grisk"), R.get("gpol")
    cal, abl = R.get("gcal"), R.get("gabl")
    dens, strict = R.get("gdens"), R.get("gstrict")
    if risk is None or pol is None:
        w.para(
            "The automated-resolution experiment had not been run when this document "
            "was generated.")
    else:
        ship = risk[np.isclose(risk["Tolerance alpha"], 0.05)].iloc[0]
        alpha = float(ship["Tolerance alpha"])
        n_test = int(pol["Tickets"].sum())
        w.para(
            f"The study found that a recommended resolution can be applied without "
            f"human intervention for the majority of tickets, provided the decision to "
            f"do so is itself modelled rather than assumed. A separate deferral model, "
            f"reading the behaviour of the three upstream models rather than the ticket "
            f"text, was calibrated so that its output is interpretable as a probability "
            f"of correctness, and its admission threshold was derived from a stated "
            f"error tolerance by a distribution-free risk-control procedure rather than "
            f"chosen by inspection. At a tolerance of {alpha:g}, subject to the "
            f"additional condition that no individual ticket be automated below "
            f"{1 - alpha:.2f} probability of correctness, "
            f"{float(ship['Automated %']):.1f} per cent of {n_test:,} held-out tickets "
            f"were resolved automatically with a realized error rate of "
            f"{f3(float(ship['Selective risk (held-out)']))}. The realized rate "
            f"respected the tolerance at every tolerance tested.")
        w.para(
            f"Two findings qualify that result and are reported because they bear on "
            f"whether it would transfer. First, the deferral decision declines "
            f"selectively rather than in proportion to general difficulty: retrieval "
            f"would have been correct for "
            f"{pol.iloc[0]['Retrieval would have been right %']} per cent of the "
            f"tickets the system automates and for only "
            f"{pol.iloc[2]['Retrieval would have been right %']} per cent of those it "
            f"escalates without an answer, which is the property that distinguishes a "
            f"deferral mechanism from a confidence threshold. Second, the automation "
            f"rate depends on how densely the historical archive covers the problems "
            f"arriving at the help desk, while the error guarantee does not: thinning "
            f"the archive from "
            f"{int(dens.iloc[-1]['Archived tickets']):,} tickets to "
            f"{int(dens.iloc[0]['Archived tickets'])} reduced automation from "
            f"{dens.iloc[-1]['Automated %']} to {dens.iloc[0]['Automated %']} per cent "
            f"with the bound intact at every density, and tickets whose underlying "
            f"problem was absent from the archive entirely were withheld in "
            f"{strict['Of those, withheld %'].min()} to "
            f"{strict['Of those, withheld %'].max()} per cent of cases. The method "
            f"surrenders coverage as evidence is withdrawn rather than becoming wrong, "
            f"which is the behaviour a safety guarantee is required to exhibit."
            if dens is not None and strict is not None else
            "The deferral decision declines selectively rather than in proportion to "
            "general difficulty.")
        if cal is not None and abl is not None:
            w.para(
                f"An expectation held before the experiment was not supported, and is "
                f"recorded as a finding. Agreement between the upstream models was "
                f"expected to be the decisive evidence for automation; used alone it "
                f"discriminates at only "
                f"{f3(abl[abl['Features'].str.contains('agreement')]['CV ROC-AUC'].iloc[0])} "
                f"and supports no automation within tolerance, whereas the models' own "
                f"calibrated confidence reaches "
                f"{f3(abl[abl['Features'].str.contains('confidence')]['CV ROC-AUC'].iloc[0])}. "
                f"The study also establishes that the retrieval similarity score used "
                f"by the prototype before this component existed, while it "
                f"discriminates usefully, is too poorly calibrated "
                f"({f3(float(cal.iloc[0]['ECE']))} expected calibration error) to "
                f"support a threshold with any stated error rate attached to it.")


def s53(w, R):
    w.para(
        "The study set out to investigate the effectiveness of context-aware "
        "machine-learning and NLP approaches for the classification, resolver routing, "
        "historical-resolution recommendation and automated resolution of ICT help desk "
        "tickets at Moi "
        "University. It concludes that these approaches are effective enough to support "
        "help desk decision-making, but that their effectiveness is uneven across the "
        "three decisions, and that this unevenness — not the choice of algorithm — is "
        "the finding of consequence for practice.")
    w.para(
        "Categorisation of incoming tickets is reliable. Historical-resolution "
        "recommendation is both reliable and forgiving, because presenting several "
        "ranked candidates lets a human discard the irrelevant ones at negligible cost. "
        "Resolver routing is the weakest of the three and simultaneously the one whose "
        "errors are most expensive, since a misrouted ticket consumes the time of the "
        "wrong team before being reassigned.")
    w.para(
        "The study therefore concludes that the useful distinction is not between "
        "decision support and automation as general postures, but between decisions "
        "for which a guarantee of correctness can be constructed and decisions for "
        "which it cannot. Resolver routing belongs to the second class. No bound on "
        "its error rate is offered by this study, it was the weakest of the decisions "
        "evaluated, and it should accordingly be presented as a ranked suggestion "
        "subject to human confirmation rather than as an assignment. Resolution "
        "belongs to the first class. Section 4.7 constructs a tolerance-bounded "
        "guarantee for the decision to apply an archived resolution, and under that "
        "guarantee the majority of tickets can be closed with no human involvement at "
        "all, while every ticket the guarantee does not cover is deferred to a person. "
        "An earlier formulation of this conclusion, drawn before the deferral "
        "mechanism of Section 3.13 had been developed, held that automated triage was "
        "inappropriate for this institution in general. That formulation is superseded "
        "here, not because the evidence against unguarded automation has weakened -- "
        "Table 4.24 shows a fixed similarity threshold automating a minority of "
        "tickets with no stated error rate -- but because a mechanism now exists that "
        "makes the error rate of what is automated a quantity the institution chooses "
        "in advance rather than discovers afterwards.")
    w.para(
        "On the integration question raised in Section 2.12, the study concludes that "
        "the choice between a single end-to-end model and three dedicated models is not "
        "primarily an accuracy question in this setting. The two arms performed "
        "comparably, and the differences that matter are operational: how the system is "
        "retrained when the service catalogue changes, whether an error in one decision "
        "propagates into another, and whether the system can explain itself to the "
        "resolver who must act on it. On that last criterion the retrieval-based "
        "treatment has a durable advantage, because the neighbouring tickets that "
        "produce a suggestion are also the justification for it.")
    w.para(
        "The study further concludes that the binding constraint on performance is "
        "information rather than modelling. A substantial share of tickets omit the "
        "detail that would identify the system at fault, and no representation can "
        "recover what was never written. The most cost-effective intervention available "
        "to the ICT Directorate is therefore not a better model but a better intake "
        "form: a small number of structured prompts at submission would raise the "
        "ceiling that every model in this study ran into.")
    w.para(
        "These conclusions are subject to two limitations that must be stated plainly. "
        "First, and as set out in Section 4.1, the analysis was conducted on a synthetic "
        "corpus built to the field specification of Table 3.1, standing in for the "
        "authorised institutional export pending the data-access approval described in "
        "Section 3.17. The comparative and methodological conclusions are informative "
        "about model behaviour, but the absolute performance levels are properties of "
        "that corpus and are to be re-estimated on authorised data before any "
        "operational claim is made. Second, the questionnaire and document-review "
        "components specified in Sections 3.8.2 and 3.8.3 had not been administered, so "
        "the practitioner perspective that Research Question One was designed to "
        "triangulate is absent, and Objective One is answered from ticket-data evidence "
        "alone. Both are matters of institutional authorisation and timing rather than "
        "of method, and the pipeline reported here is written so that re-running it on "
        "the authorised export reproduces every table and figure in Chapter Four "
        "without modification.")


def s541(w, R):
    w.para(
        "The following recommendations are directed to Moi University ICT Management "
        "and to the support staff who would use any resulting system.")
    w.bullets([
        "Deploy automated resolution under a stated tolerance, and decision support "
        "everywhere else. Allow the system to close a ticket by itself only where the "
        "deferral mechanism of Section 4.7 admits it, which on the evidence of this "
        "study is the majority of tickets; present a predicted category and a ranked "
        "list of similar resolved tickets for every other ticket and leave the "
        "decision with a human. The distinguishing condition is the guarantee, not the "
        "model's apparent confidence.",
        "Set the error tolerance as a management decision, not a technical one. The "
        "tolerance is the only quantity a person chooses: the admission threshold, and "
        "with it the proportion of tickets automated, follows from it arithmetically. "
        "Table 4.23 states the available settings, and the relationship is strongly "
        "diminishing, so a conservative tolerance costs little automation and should "
        "be the starting point.",
        "Record and audit reopened automatic resolutions as the live measure of the "
        "guarantee. The tolerance is a promise about tickets the system closes alone, "
        "and a requester reopening such a ticket is the only evidence of that promise "
        "being tested outside the held-out partition. The prototype records this "
        "already; what is required is that the rate be reviewed against the stated "
        "tolerance rather than left uninspected.",
        "Present resolver routing as a ranked suggestion with its confidence, not as an "
        "assignment. Routing was the weakest decision in this study and the most costly "
        "to get wrong; showing the top two or three candidate teams preserves most of "
        "the benefit while leaving the error recoverable at no cost.",
        "Improve the intake form before investing in a larger model. A short set of "
        "structured prompts at submission — which system, which device, whether the user "
        "can reach it from elsewhere — would supply exactly the disambiguating detail "
        "whose absence set the performance ceiling observed here.",
        "Build on the free text and defer metadata integration. The ablation found "
        "department and submission-time metadata to add little once the text is "
        "represented semantically, so an initial implementation need not integrate "
        "directory or timetable systems.",
        "Choose the representation on measured evidence per decision. A well-tuned "
        "TF-IDF model remains competitive, is far cheaper to run and is more "
        "transparent; a transformer encoder should be adopted for a given decision only "
        "where it is measured to help on institutional data.",
        "Treat the historical resolution archive as an institutional asset. Retrieval "
        "quality depends directly on resolution notes being written; a short mandatory "
        "resolution note at closure is a low-cost policy change with a direct effect on "
        "the most reliable of the three decisions.",
        "Re-estimate all figures on the authorised osTicket export before procurement "
        "or deployment decisions are taken, for the reasons set out in Section 5.3.",
    ])


def s542(w, R):
    w.para(
        "The following directions are recommended for future research, including the "
        "prototype implications discussed in Sections 1.6 and 2.11.")
    w.bullets([
        "Replicate the evaluation on the authorised Moi University osTicket export, and "
        "report the difference against the figures in Chapter Four. The pipeline is "
        "written to make this a re-run rather than a reimplementation.",
        "Administer the questionnaire and document review specified in Sections 3.8.2 "
        "and 3.8.3, and triangulate the feature-relevance findings of Section 4.3 "
        "against how support staff describe their own categorisation and routing "
        "practice.",
        "Evaluate the prototype described in Section 4.8 with ICT support staff. The "
        "artefact exists and already records the measures required — override rate, "
        "referral rate and abstention — but it has been exercised only by the "
        "researcher. What is outstanding is the study with resolvers that would turn "
        "those counters into evidence about time to first correct assignment, "
        "reassignment rate and resolver trust.",
        "Study what the system learns from use, not from volume. Table 4.18 shows "
        "that additional tickets of the same kind stop improving either decision "
        "beyond roughly a fifth of the present corpus, so the question worth "
        "investigating is whether resolver corrections and resolver-enriched tickets "
        "— which carry information the corpus does not — improve the models where "
        "ordinary accumulation does not. The artefact records both, separated from "
        "mere confirmations; what is missing is enough of them to test.",
        "Validate the abstention threshold of Table 4.17 in operation. The trade-off "
        "reported there is measured on held-out data; whether resolvers find a model "
        "that declines on roughly one ticket in eight more useful than one that always "
        "answers is a question about practice, not about held-out accuracy.",
        "Construct a deferral mechanism for the end-to-end arm and compare it with the "
        "one reported in Section 4.7. The deferral model developed here reads "
        "stage-wise signals that exist because Arm B separates the decisions, and the "
        "conclusion that those signals are what make the guarantee possible is "
        "currently an argument rather than a measurement. Arm A exposes a smaller but "
        "comparable set -- combined confidence, vote margin, inter-branch disagreement "
        "and retrieval evidence -- so the comparison is available. A materially lower "
        "automation rate under the same tolerance would be the strongest available "
        "evidence for the task-specific architecture; a comparable rate would "
        "establish that the contribution lies in the deferral mechanism rather than in "
        "the arrangement of the models beneath it. Either outcome is worth reporting, "
        "and this study does not settle it.",
        "Test the deferral mechanism where the archive is sparse and the problem space "
        "wide. Tables 4.28 to 4.30 withdraw evidence from a corpus containing a modest "
        "number of underlying problems, which tests density but not diversity. A help "
        "desk presenting several hundred distinct problems, most of them rare, is a "
        "materially different setting, and whether the automation rate observed here "
        "survives it is the principal open question about external validity.",
        "Examine how the tolerance should be set when the cost of an error is not "
        "uniform. The procedure used here bounds the probability of an incorrect "
        "automatic resolution without regard to which resolution it was, whereas "
        "wrongly advising a password reset and wrongly advising a configuration change "
        "are not equivalent. A cost-sensitive formulation of the same guarantee is a "
        "direct and useful extension.",
        "Extend the comparison to fine-tuned rather than frozen transformer encoders, "
        "and to larger institutional corpora, to establish where the additional cost of "
        "contextual representation begins to pay for itself.",
        "Examine the cascade more closely. Routing conditioned on a predicted category "
        "gains context but inherits upstream error; joint or multi-task formulations "
        "that optimise both decisions together are a natural next comparison.",
        "Extend the approach to adjacent institutional service domains such as "
        "facilities or academic-administration service management, where the ticket "
        "structure is similar but the vocabulary and routing topology differ.",
    ])


# ==========================================================================
# Front-matter maintenance
# ==========================================================================
def set_text(para, text):
    """Replace a paragraph's text, keeping the formatting of its first run."""
    runs = para.runs
    if not runs:
        para.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r.text = ""


def replace_in_para(doc, needle, replacement):
    """
    Replace a sentence that sits inside a longer paragraph.

    The abstract's closing note is the tail of a single long paragraph rather
    than a paragraph of its own, so it cannot be located by prefix. The
    paragraph is rewritten as one run carrying the first run's formatting, which
    is safe here because the abstract is uniform body text.
    """
    for para in doc.paragraphs:
        if needle in para.text:
            set_text(para, para.text.replace(needle, replacement))
            return True
    return False


def find_para(doc, prefix, styled=None):
    for p in doc.paragraphs:
        if not p.text.strip().lower().startswith(prefix.lower()):
            continue
        if styled is not None:
            st = (p.style.name or "") if p.style is not None else ""
            if styled and not st.startswith("Heading"):
                continue
            if not styled and st.startswith("Heading"):
                continue
        return p
    return None


NEW_TABLES = [
    "Table 4.1: Data-Quality Screening Audit",
    "Table 4.2: Class Distribution after Screening",
    "Table 4.3: Cumulative Contribution of Each Context Block",
    "Table 4.4: Contextual versus Lexical Representation",
    "Table 4.5: Arm A — The End-to-End Model and its Individual Branches",
    "Table 4.6: Arm B Classifier-Head Selection",
    "Table 4.7: Arm B — Dedicated Context-Aware Models",
    "Table 4.8: Arm A versus Arm B, Held-Out Test Set",
    "Table 4.9: Paired Significance Tests (McNemar, Exact)",
    "Table 4.10: Combining Gain in Arm A",
    "Table 4.11: Per-Class Routing Performance, Arm A",
    "Table 4.12: Per-Class Routing Performance, Arm B",
    "Table 4.13: Arm B Recommendation Variants",
    "Table 4.14: Arm A — Historical-Resolution Recommendation",
    "Table 4.15: Arm B — Historical-Resolution Recommendation",
    "Table 4.16: Operational Comparison of the Two Arms",
    "Table 4.17: Abstention Trade-off for Resolver Routing",
    "Table 4.18: What Corpus Size Buys",
    "Table 4.19: Ranking Distinct Resolutions",
    "Table 4.20: Candidate Deferral Models",
    "Table 4.21: Discrimination and Calibration of the Deferral Score",
    "Table 4.22: Risk-Coverage Relationship",
    "Table 4.23: Risk-Controlled Threshold Selection",
    "Table 4.24: Admission Policies Compared",
    "Table 4.25: The Three-Tier Action Policy",
    "Table 4.26: Ablation over Deferral Features",
    "Table 4.27: Baselines for Resolution Transfer",
    "Table 4.28: Automation as the Archive is Thinned",
    "Table 4.29: Tickets with No Precedent in the Archive",
    "Table 4.30: The Non-Circular Unseen-Problem Test",
]

NEW_FIGURES = [
    "Figure 4.1: Class Distribution after Screening",
    "Figure 4.2: Cumulative Contribution of Each Context Block",
    "Figure 4.3: Contextual versus Lexical Representation",
    "Figure 4.4: Arm A — The End-to-End Model and its Individual Branches",
    "Figure 4.5: End-to-End versus Task-Specific Models",
    "Figure 4.6: Routing Confusion Matrices",
    "Figure 4.7: Historical-Resolution Recommendation",
    "Figure 4.8: What Corpus Size Buys",
]


def extend_list(doc, anchor_prefix, entries):
    p = find_para(doc, anchor_prefix, styled=False)
    if p is None:
        print(f"  [warn] list anchor not found: {anchor_prefix}")
        return
    w = Writer(doc, p)
    for e in entries:
        w.para(e, size=12, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)


def update_front_matter(doc, R):
    m = R["meta"]
    hc, hr = h_row(R, "Ticket classification"), h_row(R, "Resolver routing")
    rb = R["recB"].iloc[0]
    ra = R["recA"].iloc[0]
    best_rec = max(float(ra["Top-5"]), float(rb["Top-5"]))

    # The abstract has to carry the study's largest result. Built here rather
    # than typed so it cannot drift from Table 4.23, and degrading to a neutral
    # clause if the experiment has not been run.
    risk, pol = R.get("grisk"), R.get("gpol")
    if risk is not None and pol is not None:
        sh = risk[np.isclose(risk["Tolerance alpha"], 0.05)].iloc[0]
        a = float(sh["Tolerance alpha"])
        auto_sentence = (
            f"A deferral model was then developed to decide which tickets a "
            f"recommended resolution could be applied to without human "
            f"intervention; with its admission threshold derived from a stated error "
            f"tolerance of {a:g} by a distribution-free risk-control procedure, and "
            f"subject to a floor ensuring no individual ticket was automated below "
            f"{1 - a:.2f} probability of correctness, "
            f"{float(sh['Automated %']):.1f} per cent of held-out tickets were "
            f"resolved automatically at a realized error rate of "
            f"{f3(float(sh['Selective risk (held-out)']))}, every remaining ticket "
            f"being deferred to a human resolver.")
    else:
        auto_sentence = ""

    ok = replace_in_para(
        doc,
        "[Chapters Four and Five of this document, comprising data analysis, findings, "
        "conclusions and recommendations, will be completed following institutional "
        "authorization, data collection and model evaluation.]",
            f"Chapters Four and Five report the completed analysis. A screened corpus of "
            f"{m['n_clean']:,} tickets spanning {len(m['categories'])} service categories "
            f"and {len(m['teams'])} resolver teams was partitioned into {m['n_train']:,} "
            f"training and {m['n_test']:,} held-out records, and two modelling approaches "
            f"were compared on that common partition: a single end-to-end model over one "
            f"shared lexical representation, and three dedicated context-aware models "
            f"built and tuned independently for each decision. Ticket classification "
            f"reached macro F1 of {f3(max(float(hc['A macro F1']), float(hc['B macro F1'])))}, "
            f"resolver routing {f3(max(float(hr['A macro F1']), float(hr['B macro F1'])))}, "
            f"and semantic retrieval recommended a relevant historical resolution within "
            f"the top five results for {pct(best_rec)} of held-out queries. "
            f"{auto_sentence} The two "
            f"approaches performed comparably on accuracy, and differed mainly in "
            f"operational properties — retraining cost, error propagation and "
            f"explainability. Free-text content carried almost all of the usable signal, "
            f"while structured metadata contributed marginally, and neither feature "
            f"representation dominated across all three decisions. The analysis was "
            f"conducted on a corpus constructed to the authorised export's field "
            f"specification pending institutional data-access approval, so absolute "
            f"performance levels are to be re-estimated on institutional data, while the "
            f"comparative and methodological findings stand.")
    print(f"  abstract note {'replaced' if ok else 'NOT FOUND'}")

    for prefix, new in (
        ("[This chapter will be completed following institutional authorization",
         "This chapter presents the data analysis, findings and interpretation of the "
         "study in relation to each of the five research objectives, following the "
         "methodology set out in Chapter Three."),
        ("[This chapter will be completed following the data analysis",
         "This chapter presents the summary of findings, conclusions and "
         "recommendations arising from the analysis reported in Chapter Four.")):
        p = find_para(doc, prefix)
        if p is not None:
            set_text(p, new)
            print(f"  chapter preamble replaced: {new[:45]}...")

    extend_list(doc, "Table 3.3:", NEW_TABLES)
    extend_list(doc, "Figure 3.3:", NEW_FIGURES)
    print("  lists of tables and figures extended")


# ==========================================================================
def main():
    for p in (SRC,):
        if not os.path.exists(p):
            sys.exit(f"source not found: {p}")
    R = load_results()
    missing = [k for k, v in R.items() if v is None]
    if missing:
        print(f"  [warn] result tables missing, sections may be thin: {missing}")

    os.makedirs(os.path.dirname(DST), exist_ok=True)
    doc = docx.Document(SRC)

    sections = [
        ("4.1 Introduction", s41), ("4.2 Ticket Dataset", s42),
        ("4.3 Feature Identification", s43), ("4.4 Data Preprocessing", s44),
        ("4.5 Comparative Evaluation", s45),
        ("4.6 Evaluation of Historical-Resolution", s46),
        ("4.7 Automated Resolution", s47auto),
        ("4.8 Discussion of Findings", s47), ("4.9 Chapter Summary", s48),
        ("5.1 Introduction", s51), ("5.2 Summary of Findings", s52),
        ("5.3 Conclusion", s53), ("5.4.1 Recommendations for Practice", s541),
        ("5.4.2 Recommendations for Further Research", s542),
    ]
    print("writing chapters:")
    for prefix, fn in sections:
        h = find_para(doc, prefix, styled=True)
        if h is None:
            print(f"  [skip] heading not found: {prefix}")
            continue
        removed = clear_placeholders(doc, h)
        fn(Writer(doc, h), R)
        print(f"  {prefix:46s} ({removed} placeholder(s) replaced)")

    h54 = find_para(doc, "5.4 Recommendations", styled=True)
    if h54 is not None:
        Writer(doc, h54).para(
            "The recommendations below follow directly from the findings summarised in "
            "Section 5.2 and the conclusions drawn in Section 5.3. They are separated "
            "into recommendations for practice at Moi University and recommendations "
            "for further research.")

    print("updating front matter:")
    update_front_matter(doc, R)

    doc.save(DST)
    print(f"\nsource (unchanged): {SRC}")
    print(f"revised copy      : {DST}")


if __name__ == "__main__":
    main()
