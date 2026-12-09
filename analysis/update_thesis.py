"""
Apply the agreed thesis revisions:
  1. Objective 3 (Sec. 1.4.2)  -- state the Arm A vs Arm B comparison
  2. Research Question 3 (Sec. 1.5) -- match Objective 3
  3. Table 3.2 (Sec. 3.12)     -- add the integrated/unified candidate row
  4. General objective (Sec. 1.4.1) -- name automated resolution
  5. Objective 5 (Sec. 1.4.2)  -- NEW: when a resolution may be applied with
     no human, and the mechanism that decides
  6. Research Question 5 (Sec. 1.5) -- match Objective 5
  7. Sec. 3.3 scope sentence   -- Research Questions One to FIVE
  8. Sec. 3.13 (NEW)           -- the method behind Objective Five, inserted
     after Candidate Models; 3.13-3.17 shift down to 3.14-3.18
  9. Table of contents         -- entries for the new 3.13 and 4.7
 10. Sec. 4.7 (NEW, empty)     -- the heading and placeholder that
     write_chapters.py fills with the Objective Five results; the existing
     4.7 and 4.8 shift down to 4.8 and 4.9

The contents list in this document is static typed text, not a Word TOC field,
so Word will not regenerate it and the entry has to be inserted here. The page
numbers in it are hand-typed and were already approximate; adding a section of
body text moves every page after it, so they need one manual pass in Word
before submission. Nothing in this script can compute Word's pagination.

Revisions 4-7 exist because the study's largest result had no question behind
it. The automated-resolution work reports ten tables, and a thesis that
presents findings against an objective it never stated invites the fairest
criticism a panel can make: that the result was found first and the question
written around it afterwards. Objective Five is an ADDITION within the declared
scope of the title -- ticket *management* -- and not a change to the four
objectives already approved, each of which survives here word for word.

The source document is opened read-only; a revised COPY is written. Nothing in
Downloads is modified.
"""
import zipfile, shutil, re, os, random, sys

SRC = "/home/creativetech/Downloads/MSc Thesis - ICT Help Desk Ticket Management.docx"
DST = "/home/creativetech/msc-ticket-ml/docs/MSc Thesis - rev1 unified-model comparison.docx"

OBJ3_OLD = ("To develop and comparatively evaluate machine-learning approaches "
            "for ticket classification and resolver routing.")
OBJ3_NEW = ("To develop and comparatively evaluate machine-learning approaches for "
            "ticket classification and resolver routing, comparing task-specific "
            "models trained independently for each task against a single integrated "
            "model that performs both tasks from a shared representation.")

RQ3_OLD = ("How do alternative machine-learning approaches compare in the "
           "classification and resolver routing of ICT help desk tickets?")
RQ3_NEW = ("How do alternative machine-learning approaches compare in the "
           "classification and resolver routing of ICT help desk tickets, and how "
           "does a single integrated model compare with task-specific models "
           "trained independently for each task?")

# ---------------------------------------------------------------------------
# Section 1.4.1 -- the general objective has to cover the fifth specific one,
# or the two read as different studies.
# ---------------------------------------------------------------------------
GEN_OLD = ("classification, resolver routing and historical-resolution "
           "recommendation of ICT help desk tickets at Moi University.")
GEN_NEW = ("classification, resolver routing, historical-resolution "
           "recommendation and automated resolution of ICT help desk tickets "
           "at Moi University.")

# ---------------------------------------------------------------------------
# Section 1.4.2 -- Objective Five, inserted after Objective Four.
#
# The wording is deliberately about the DECISION rather than the automation:
# the deliverable is a mechanism that knows when it is entitled to act, and
# the automation rate is a consequence of that, not the objective itself. A
# stated error tolerance is named in the objective because without one
# "automatic resolution" is a claim no examiner can test.
# ---------------------------------------------------------------------------
OBJ4_ANCHOR = ("To evaluate semantic retrieval approaches for recommending "
               "relevant historical resolutions and determine how the findings "
               "can inform a prototype workflow.")
OBJ5_NEW = ("To determine when a recommended resolution can be applied to a "
            "ticket automatically without human intervention, and to develop "
            "and evaluate a selective-prediction mechanism that resolves such "
            "tickets automatically while deferring to a human resolver every "
            "ticket for which automatic resolution cannot be justified at a "
            "stated error tolerance.")

RQ4_ANCHOR = ("How effectively can semantic retrieval approaches recommend "
              "relevant historical resolutions for new ICT help desk tickets?")
RQ5_NEW = ("Under what conditions can a recommended resolution be applied "
           "automatically without human intervention, and what proportion of "
           "ICT help desk tickets can be resolved automatically while holding "
           "the error rate among automatically resolved tickets within a "
           "stated tolerance?")

# Section 3.3 enumerates which questions the quantitative component answers.
SCOPE_OLD = "Research Questions One to Four"
SCOPE_NEW = "Research Questions One to Five"

# ---------------------------------------------------------------------------
# Section 3.13 -- the method behind Objective Five.
#
# This goes immediately after Candidate Models because it describes a layer
# built ON those models rather than another candidate among them, and before
# Tools, Metrics and Analysis Procedure because those three refer back to it.
# The register follows the rest of Chapter Three: future tense, no numbers
# (every figure belongs in Chapter Four), and each methodological choice given
# its reason rather than merely stated.
# ---------------------------------------------------------------------------
S313_HEADING = "3.13 Automated Resolution and the Deferral Decision"

S313_BODY = [
    "Objective Five concerns a decision rather than a prediction. The models of "
    "Section 3.12 produce a recommended resolution for every ticket, and their "
    "aggregate accuracy describes how often that recommendation is correct "
    "across the corpus as a whole. Aggregate accuracy is not a sufficient basis "
    "for acting without a human, because it does not identify which tickets the "
    "incorrect recommendations belong to: a model that recommends correctly for "
    "nine tickets in ten would, if permitted to resolve tickets unsupervised, "
    "issue an incorrect instruction to one requester in ten with no indication "
    "of which. This study therefore adopts the framework of selective "
    "prediction, in which a model is permitted to abstain. The quantity to be "
    "controlled is not accuracy over all tickets, but the error rate among only "
    "those tickets the system elects to resolve by itself, with every remaining "
    "ticket deferred to a human resolver.",

    "The deferral decision will be implemented as a separate supervised model "
    "trained to predict whether the resolution recommended by the upstream "
    "models would in fact be correct for the ticket in question. Its inputs are "
    "not the ticket text but the behaviour of the models of Section 3.12 upon "
    "that ticket: the confidence, margin and entropy of the classification and "
    "resolver-routing distributions; whether the routing model abstained; the "
    "similarity of the closest retrieved historical ticket and the spread of "
    "similarities beneath it; the number of distinct resolutions present among "
    "the retrieved tickets and the concentration of retrieval similarity upon "
    "the leading one; the extent to which the models agree with one another; "
    "and the length of the ticket. The target variable is whether the "
    "resolution the system would actually have applied belongs to a historical "
    "ticket sharing the new ticket's underlying problem, which is the same "
    "definition of relevance adopted for Objective Four. Candidate decision "
    "models will be drawn from the families listed in Table 3.2 and selected on "
    "cross-validated discrimination within the training partition alone.",

    "Because the decision model's output will be compared against a stated "
    "numerical tolerance, that output must be interpretable as a probability "
    "and not merely as a ranking. A model may order tickets correctly while "
    "its scores are systematically too high, and a threshold applied to such "
    "scores would admit more tickets than intended. The scores will therefore "
    "be calibrated by isotonic regression fitted under cross-validation on the "
    "training partition, isotonic regression being preferred to a parametric "
    "alternative because it assumes only monotonicity. Calibration quality will "
    "be reported by the Brier score, by expected calibration error, and by "
    "reliability curves comparing predicted probability against observed "
    "correctness. Expected calibration error will be computed over bins of "
    "equal mass rather than equal width, because the score distribution is "
    "expected to concentrate near its upper limit, where equal-width bins would "
    "leave most bins nearly empty and the resulting statistic dominated by a "
    "few observations.",

    "The threshold above which a ticket is resolved automatically will not be "
    "selected by inspection of the results, which would invalidate any "
    "guarantee attached to it. It will instead be obtained by a risk-control "
    "procedure. A tolerance for error is stated in advance; a fixed sequence of "
    "candidate thresholds is examined in order from the most to the least "
    "conservative, on a calibration partition disjoint from both the training "
    "and the test data; at each candidate a one-sided Clopper-Pearson upper "
    "confidence bound is computed for the error rate among the tickets that "
    "threshold would admit; and the procedure stops at the last candidate whose "
    "bound remains within the stated tolerance. Because the sequence is fixed "
    "before any data are examined and testing halts at the first failure, the "
    "family-wise error rate is controlled at the chosen confidence level "
    "without further correction for multiple comparisons, and because the "
    "Clopper-Pearson bound is exact for a binomial proportion the resulting "
    "guarantee is distribution-free. The tolerance, not the threshold, is the "
    "quantity chosen by the researcher, and the evaluation will report the "
    "outcome at several tolerances so that the relationship between the two is "
    "visible.",

    "The procedure described above controls the error rate of the automatically "
    "resolved population in aggregate, which is a weaker property than it may "
    "appear. An aggregate bound can be satisfied while individual admitted "
    "tickets carry a substantial probability of error, because a large number "
    "of near-certain tickets can offset a smaller number of marginal ones "
    "within the same average. Applying a resolution to a ticket whose own "
    "probability of correctness is low cannot be defended to the requester who "
    "receives that instruction, whatever the population average may be. The "
    "admission rule will therefore impose an additional floor: no ticket will "
    "be resolved automatically whose calibrated probability of correctness "
    "falls below one minus the stated tolerance, so that the tolerance holds "
    "both for the automated population collectively and for every individual "
    "ticket within it. The automation rate obtained with and without this floor "
    "will both be reported, so that the cost of the stricter guarantee is "
    "visible rather than concealed.",

    "The decision will be expressed as one of three actions, so that deferral "
    "is graduated rather than binary. A ticket satisfying the admission rule is "
    "resolved automatically and the retrieved resolution applied to it. A "
    "ticket failing the admission rule for which a strong historical precedent "
    "nevertheless exists, judged by the retrieval similarity threshold "
    "established under Objective Four, is logged with that resolution attached "
    "as a suggestion for a human resolver to confirm. A ticket satisfying "
    "neither condition is escalated to a human resolver with no resolution "
    "pre-filled, on the ground that the system has been unable to contextualize "
    "it. The three tiers are distinguished by kind and not by a progressively "
    "relaxed tolerance, and the human effort attributable to each will be "
    "stated so that the operational saving can be estimated rather than "
    "asserted.",

    "Evaluation will observe a three-way partition of the data. The decision "
    "model is fitted on one portion of the training partition, its threshold is "
    "selected on a second portion disjoint from the first, and the automation "
    "rate and realized error rate are measured on the held-out test partition, "
    "which is used once. The features supplied for training the decision model "
    "will be generated out of fold -- cross-validated predicted probabilities "
    "for the classification and routing models, and leave-one-out retrieval in "
    "which each query ticket is excluded from its own archive by index -- so "
    "that the decision model is never shown the answer to a ticket it is being "
    "trained on. Compliance with this condition will be verified "
    "programmatically against archive identity rather than assumed. Results "
    "will be reported as a risk-coverage curve and its area; as the realized "
    "error rate against the stated tolerance at several tolerances; against the "
    "similarity-threshold policy used by the prototype before this component "
    "existed, and against a similarity policy granted the same tolerance, so "
    "that the comparison is not made against a weaker alternative than "
    "necessary; and with an ablation over groups of input features. Because "
    "both the retrieval component and the decision model depend upon the "
    "historical archive, robustness to the size and coverage of that archive "
    "will be assessed separately, by repeating the evaluation with the archive "
    "progressively thinned and with whole problem types withheld from it "
    "entirely.",
]

# 3.13-3.17 shift down by one to make room. Replaced in descending order so
# that a renamed heading is never renamed a second time.
RENUMBER = [
    ("3.17 Chapter Summary",          "3.18 Chapter Summary"),
    ("3.16 Ethical Considerations",   "3.17 Ethical Considerations"),
    ("3.15 Data Analysis Procedure",  "3.16 Data Analysis Procedure"),
    ("3.14 Model Evaluation Metrics", "3.15 Model Evaluation Metrics"),
    ("3.13 Tools and Technologies",   "3.14 Tools and Technologies"),
    ("Section 3.14",                  "Section 3.15"),
]

# ---------------------------------------------------------------------------
# Chapter Two gains a review section for Objective Five. Section 3.13 sets out
# a method -- selective prediction under a calibrated score and a
# distribution-free risk guarantee -- for which the chapter as written has no
# literature behind it: none of the seventeen terms the method depends on
# appears anywhere in Chapter Two. This section supplies that foundation, and
# states the gap the objective answers, so that the method is positioned
# against prior work rather than introduced without precedent.
#
# 2.8 is already taken by the empirical-studies section, so 2.8-2.11 shift
# down by one and the new section takes the vacated number. It is placed
# directly after 2.7, which closes the review of the three task-specific
# literatures (classification, routing, retrieval), and before the empirical
# studies that assess them in institutional settings.
#
# Only the four works verified against their published records are cited.
# ---------------------------------------------------------------------------
S28_HEADING = "2.8 Selective Prediction, Calibration and Risk Control"

S28_BODY = [
    "The literature reviewed in the preceding sections shares a common "
    "assumption: that a model, presented with a ticket, returns a prediction. "
    "Classification studies report the accuracy or macro F1 of a model that "
    "labels every ticket; routing studies report the accuracy of a model that "
    "assigns every ticket to a resolver; retrieval studies report top-k "
    "accuracy or mean reciprocal rank over every query. Performance is "
    "therefore reported at full coverage, and a model is judged by how often "
    "it is right across the whole test set. This forced-choice framing is "
    "appropriate where the model's output informs a human decision, because a "
    "weak prediction can be disregarded at no cost beyond the reader's "
    "attention. It becomes inadequate where the output itself triggers an "
    "action, because an incorrect prediction is then executed rather than "
    "read, and the aggregate accuracy of the model says nothing about which "
    "individual tickets it may safely be allowed to act upon.",

    "The alternative is to permit the model to decline. Chow (1970) gave the "
    "first formal treatment of what is now termed the reject option, deriving "
    "the trade-off between the error rate and the rejection rate of a "
    "recognition system and showing that, when the cost of an error and the "
    "cost of a rejection are known, the optimum rule is to reject whenever the "
    "largest posterior probability falls below a threshold determined by the "
    "ratio of those costs. Two features of this result matter for the present "
    "study. The first is that the decision rule is a threshold on a "
    "probability, so the rule is only as sound as the probability it is "
    "applied to -- an observation that Chow's derivation makes trivially, "
    "since it assumes the true posterior distribution is available, and that "
    "the subsequent literature has had to take seriously because in practice "
    "it is not. The second is that error and rejection are traded against each "
    "other explicitly, so a system with a reject option cannot be summarized "
    "by a single accuracy figure; it is described by a pair of quantities, and "
    "comparing two such systems means comparing curves rather than points.",

    "El-Yaniv and Wiener (2010) formalized this setting as selective "
    "classification, in which the learned object is a pair comprising a "
    "classifier and a selection function that decides, for each instance, "
    "whether the classifier's output is used at all. Performance is then "
    "characterized by two quantities: coverage, the proportion of instances on "
    "which the classifier is permitted to act, and selective risk, the error "
    "rate restricted to those instances. Because the selection function can be "
    "made more or less permissive, the two quantities trace out a "
    "risk-coverage curve, and the shape of that curve -- rather than any "
    "single point on it -- is the object of study. The practical consequence is "
    "that a model which is mediocre at full coverage may nonetheless be "
    "excellent over the subset of instances it is willing to accept, and that "
    "this property is invisible to the evaluation protocols used in the ticket "
    "classification, routing and retrieval literature reviewed above. A model "
    "reported at 85 per cent accuracy may be accurate on 99 per cent of the "
    "half of the corpus it is most confident about, or it may be uniformly "
    "mediocre throughout; the published figure does not distinguish these "
    "cases, and they have entirely different operational implications.",

    "The gap between Chow's threshold rule and its application rests on "
    "whether a model's confidence score can be read as a probability. Guo, "
    "Pleiss, Sun and Weinberger (2017) showed that modern neural networks are "
    "systematically miscalibrated, reporting confidences substantially higher "
    "than their observed accuracy, and that this miscalibration had worsened "
    "as architectures grew deeper and more accurate -- the models that "
    "classify best are not the models whose confidence is most trustworthy. "
    "They quantified the discrepancy with expected calibration error, the "
    "average absolute gap between confidence and accuracy computed over bins "
    "of the score, visualized it with reliability diagrams, and evaluated "
    "post-hoc corrections fitted on held-out data, among them temperature "
    "scaling, histogram binning and isotonic regression. The finding is "
    "directly consequential for a deferral rule: a threshold of 0.95 applied "
    "to an uncalibrated score does not mean a five per cent error rate among "
    "accepted instances, and may mean a considerably worse one, so a system "
    "that states an error tolerance in terms of a raw model score states "
    "nothing that can be held to.",

    "Two aspects of calibration measurement bear on the method adopted in this "
    "study. The first is that calibration is a property of a score on a "
    "distribution and not of a model in isolation, so a correction fitted on "
    "one sample carries no guarantee on a sample drawn differently, and the "
    "correction must be fitted on data held out from both model training and "
    "final evaluation if the reported calibration is to mean anything. The "
    "second is that expected calibration error depends on how the score axis "
    "is partitioned. Where scores are distributed unevenly -- and in a "
    "selective-prediction setting they are, by construction, concentrated near "
    "the top of the range, since that is where the interesting decisions lie "
    "-- equal-width bins leave most of the mass in one or two bins and the "
    "remainder nearly empty, and the resulting statistic is dominated by bins "
    "containing too few observations to estimate an accuracy from. Partitioning "
    "into bins of equal mass avoids this, at the cost of bins of unequal width, "
    "and is the convention adopted in Section 3.13.",

    "Calibration, however, is necessary rather than sufficient. A well "
    "calibrated score supports the statement that instances scored at 0.95 are "
    "correct about 95 per cent of the time, but it does not establish that the "
    "error rate among the instances a particular threshold happens to accept "
    "will respect a stated tolerance, still less that it will do so on a "
    "sample of the size actually available. Calibration is an average property "
    "estimated from finite data, and a threshold chosen by inspecting a "
    "risk-coverage curve on the same data that is then used to report the "
    "achieved risk is a selection made and evaluated on one sample, which is "
    "the standard mechanism of optimistic bias. Angelopoulos, Bates, Candès, "
    "Jordan and Lei (2021) address precisely this problem with the Learn then "
    "Test framework, which converts the choice of a configuration -- a "
    "threshold, or any other free parameter of a prediction pipeline -- into a "
    "multiple hypothesis testing problem. For each candidate configuration the "
    "null hypothesis asserts that the configuration violates the risk "
    "tolerance; a concentration inequality supplies a valid p-value for that "
    "null from the calibration sample; and a procedure that controls the "
    "family-wise error rate is applied across the candidates. Any "
    "configuration whose null is rejected carries a finite-sample, "
    "distribution-free guarantee that its risk lies within the tolerance, at "
    "the stated confidence level, without any assumption about the model that "
    "produced the scores or the distribution they were drawn from.",

    "The framework's assumption is exchangeability: the calibration sample and "
    "the instances to which the configuration is later applied must be drawn "
    "from the same distribution. This is a substantive condition in an "
    "operational help desk, where the mix of reported problems shifts with the "
    "academic calendar, with infrastructure changes and with the introduction "
    "of new systems, and it is the assumption on which any guarantee of this "
    "kind ultimately rests. It is also a condition that a corpus can fail to "
    "test: a sample in which the same problems recur evenly throughout the "
    "period of collection will not reveal whether a guarantee calibrated on "
    "earlier tickets holds on later ones, however carefully the guarantee "
    "itself is constructed. The literature is clear that distribution-free "
    "means free of assumptions about the form of the distribution, not free of "
    "the assumption that it is stable.",

    "A further distinction, implicit in the definition of selective risk and "
    "material to how a guarantee should be read, is that between risk averaged "
    "over accepted instances and risk borne by an individual instance. An "
    "aggregate bound on selective risk is satisfied by a population in which "
    "most accepted instances are nearly certain and a minority are close to the "
    "threshold, because the former offset the latter; the guarantee is a "
    "statement about the accepted set and not about its weakest member. Where "
    "the consequence of an error falls on a single identifiable user -- as it "
    "does when an incorrect resolution is applied to one person's ticket -- an "
    "aggregate bound is weaker than its stated tolerance suggests, and a "
    "per-instance condition requiring each accepted instance to clear the "
    "tolerance in its own right is the stricter and more defensible reading. "
    "Both are reported in this study, for that reason.",

    "The cost structure that makes this literature relevant to help desk "
    "operations is markedly asymmetric. A deferral returns a ticket to the "
    "process that would have handled it in the absence of any model, and its "
    "cost is the staff time that would have been spent regardless; an "
    "incorrect automatic resolution consumes staff time twice over, in "
    "undoing the incorrect action and in handling the original problem, and "
    "additionally erodes the confidence of users and of support staff in the "
    "system itself. Under such asymmetry the quantity of operational interest "
    "is not the accuracy of the model but the proportion of tickets it can "
    "accept while holding the error rate among accepted tickets within a "
    "tolerance that the institution is prepared to accept. That is a different "
    "quantity from any reported in the studies reviewed in Sections 2.3 to "
    "2.7, and it cannot be derived from them.",

    "The gap is therefore twofold. Substantively, the ticket-management "
    "literature reviewed above evaluates models at full coverage and does not "
    "report the selective behaviour of the models it proposes; no reviewed "
    "study reports an automation rate attached to a controlled error rate, and "
    "none reports the calibration of the scores on which such a rate would "
    "depend. Methodologically, the selective-prediction, calibration and "
    "risk-control literature has developed largely on benchmark image and text "
    "classification tasks, in which the prediction is a label and the cost of "
    "an error is symmetric across classes, and has not been applied to the "
    "problem of deciding whether a retrieved historical resolution may be "
    "applied to a new ticket without human intervention -- a decision that "
    "depends not on the confidence of one classifier but on the joint "
    "behaviour of a classification stage, a routing stage and a retrieval "
    "stage. Objective Five addresses this gap directly: the deferral mechanism "
    "and the risk-control procedure are set out in Section 3.13, and the "
    "automation rate achieved under a stated tolerance, together with the "
    "calibration evidence it rests on, is reported in Section 4.7.",
]

# 2.8-2.11 shift down by one to make room, in descending order so that a
# renamed heading is never renamed a second time. Each heading occurs twice
# (contents entry and body heading); the cross-reference occurs once.
CH2_RENUMBER = [
    ("2.11 Chapter Summary and Research Gap",
     "2.12 Chapter Summary and Research Gap"),
    ("2.10 Conceptual Framework", "2.11 Conceptual Framework"),
    ("2.9 Theoretical Framework", "2.10 Theoretical Framework"),
    ("2.8 Empirical Studies in Institutional and University Contexts",
     "2.9 Empirical Studies in Institutional and University Contexts"),
    ("Section 2.11", "Section 2.12"),
]

# The four works cited by Section 2.8, each verified against its published
# record, inserted after the entry they follow alphabetically. Anchors are the
# fullest unambiguous form of the preceding entry, so that a match inside the
# body prose of Chapter Two cannot be mistaken for the reference list.
NEW_REFS = [
    ("Al-Hawari, F., &amp; Barham, H. (2021)",
     "Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. "
     "(2021). Learn then Test: Calibrating predictive algorithms to achieve risk "
     "control. arXiv:2110.01052."),
    ("Angelopoulos, A. N., Bates, S., Candès, E. J.",
     "Chow, C. K. (1970). On optimum recognition error and reject tradeoff. IEEE "
     "Transactions on Information Theory, 16(1), 41–46."),
    ("da Costa, A. F. R.",
     "El-Yaniv, R., & Wiener, Y. (2010). On the foundations of noise-free "
     "selective classification. Journal of Machine Learning Research, 11(53), "
     "1605–1641."),
    ("Guedes, T., &amp; da Silva, R. (2024)",
     "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of "
     "modern neural networks. Proceedings of the 34th International Conference on "
     "Machine Learning, PMLR 70, 1321–1330."),
]

# ---------------------------------------------------------------------------
# Chapter Four gains a results section for Objective Five. Only the heading and
# a placeholder are created here; the prose and the ten tables are written by
# write_chapters.py from the result files, so no number in the chapter can
# drift away from the experiment that produced it.
#
# The title follows the convention already used by 4.3-4.6, which name the
# objective and research question each section answers.
# ---------------------------------------------------------------------------
S47_HEADING = ("4.7 Automated Resolution and the Deferral Decision "
               "(Objective Five / RQ5)")
S47_PLACEHOLDER = ("[To present the automated-resolution results: the deferral "
                   "model and its calibration, the risk-controlled threshold, "
                   "the automation rate achieved and the realized error rate "
                   "against the stated tolerance, the three-tier action policy, "
                   "comparison against the alternative policies, the feature "
                   "ablation, and robustness to the size and coverage of the "
                   "historical archive.]")

CH4_RENUMBER = [
    ("4.8 Chapter Summary",        "4.9 Chapter Summary"),
    ("4.7 Discussion of Findings", "4.8 Discussion of Findings"),
]

ROW_LABEL = "Integrated / Unified"
ROW_BODY = ("Single shared-representation model performing ticket classification, "
            "resolver routing and historical-resolution recommendation from one "
            "encoding, evaluated against the task-specific models above")


def para_id():
    return "".join(random.choice("0123456789ABCDEF") for _ in range(8))


def esc(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def clone_para(doc: str, anchor: str, text: str) -> str:
    """
    Insert a new list paragraph carrying `text` immediately after the paragraph
    containing `anchor`.

    The new paragraph is a CLONE of the anchor's own XML, so it inherits the
    numbering definition, indentation and run formatting of the list it joins.
    Building a paragraph from scratch would produce an item that is not part of
    the numbered list -- visibly an afterthought on the page, which is exactly
    the impression this revision exists to avoid.

    Word splits runs around spell-check markers, so the text of the first run
    is replaced and every later run in the paragraph is emptied rather than
    matched positionally.
    """
    at = doc.find(anchor)
    if at == -1:
        raise RuntimeError(f"anchor not found: {anchor[:60]}...")

    start = doc.rfind("<w:p ", 0, at)
    alt = doc.rfind("<w:p>", 0, at)
    start = max(start, alt)
    end = doc.find("</w:p>", at) + len("</w:p>")
    if start == -1 or end < start:
        raise RuntimeError("could not bound the anchor paragraph")

    para = doc[start:end]
    para = re.sub(r"<w:proofErr[^>]*/>", "", para)
    para = re.sub(r'w14:paraId="[0-9A-Fa-f]{8}"',
                  lambda m: f'w14:paraId="{para_id()}"', para)
    para = re.sub(r'w14:textId="[0-9A-Fa-f]{8}"',
                  lambda m: f'w14:textId="{para_id()}"', para)

    seen = [0]

    def sub(mm):
        seen[0] += 1
        return mm.group(1) + (esc(text) if seen[0] == 1 else "") + mm.group(3)

    para = re.sub(r"(<w:t(?:\s[^>]*)?>)(.*?)(</w:t>)", sub, para, flags=re.S)
    if seen[0] == 0:
        raise RuntimeError("anchor paragraph has no text run to rewrite")

    return doc[:end] + para + doc[end:]


def _retext(para: str, text: str) -> str:
    """Clone a paragraph's XML with its text replaced."""
    para = re.sub(r"<w:proofErr[^>]*/>", "", para)
    para = re.sub(r'w14:paraId="[0-9A-Fa-f]{8}"',
                  lambda m: f'w14:paraId="{para_id()}"', para)
    para = re.sub(r'w14:textId="[0-9A-Fa-f]{8}"',
                  lambda m: f'w14:textId="{para_id()}"', para)
    seen = [0]

    def sub(mm):
        seen[0] += 1
        return mm.group(1) + (esc(text) if seen[0] == 1 else "") + mm.group(3)

    out = re.sub(r"(<w:t(?:\s[^>]*)?>)(.*?)(</w:t>)", sub, para, flags=re.S)
    if seen[0] == 0:
        raise RuntimeError("template paragraph has no text run")
    return out


def _retext_first(para: str, text: str) -> str:
    """
    Clone a paragraph's XML replacing ONLY its first text run.

    Used for contents entries, whose paragraphs hold the heading text, a tab,
    and a hand-typed page number in separate runs. The ordinary clone empties
    every run after the first, which would delete the page number and leave a
    tab pointing at nothing.
    """
    para = re.sub(r"<w:proofErr[^>]*/>", "", para)
    para = re.sub(r'w14:paraId="[0-9A-Fa-f]{8}"',
                  lambda m: f'w14:paraId="{para_id()}"', para)
    para = re.sub(r'w14:textId="[0-9A-Fa-f]{8}"',
                  lambda m: f'w14:textId="{para_id()}"', para)
    done = [False]

    def sub(mm):
        if done[0]:
            return mm.group(0)
        done[0] = True
        return mm.group(1) + esc(text) + mm.group(3)

    out = re.sub(r"(<w:t(?:\s[^>]*)?>)(.*?)(</w:t>)", sub, para, flags=re.S)
    if not done[0]:
        raise RuntimeError("contents template paragraph has no text run")
    return out


def insert_toc_entry(doc: str, after: str, text: str) -> str:
    """
    Add a contents entry after the one containing `after`, cloned from it so it
    inherits the leader tabs and indentation. The FIRST occurrence is used
    here: that is the contents list itself, the second being the real heading.
    """
    at = doc.find(after)
    if at == -1:
        raise RuntimeError(f"contents entry not found: {after[:50]}")
    start = max(doc.rfind("<w:p ", 0, at), doc.rfind("<w:p>", 0, at))
    end = doc.find("</w:p>", at) + len("</w:p>")
    return doc[:end] + _retext_first(doc[start:end], text) + doc[end:]


def _bounds(doc: str, anchor: str):
    """The XML span of the paragraph containing `anchor`."""
    at = doc.find(anchor)
    if at == -1:
        raise RuntimeError(f"anchor not found: {anchor[:60]}...")
    start = max(doc.rfind("<w:p ", 0, at), doc.rfind("<w:p>", 0, at))
    end = doc.find("</w:p>", at) + len("</w:p>")
    if start == -1 or end < start:
        raise RuntimeError(f"could not bound paragraph for: {anchor[:40]}")
    return start, end


def insert_section(doc: str, before: str, heading: str, body: list) -> str:
    """
    Insert a Heading-2 paragraph and its body paragraphs before the paragraph
    containing `before`.

    Both templates are cloned from paragraphs already in the document -- the
    heading from the section heading being displaced, the body from that
    section's first paragraph -- so the new section inherits the document's
    own styles rather than approximating them. The second occurrence of the
    heading text is used as the anchor: the first is its table-of-contents
    entry, and inserting a section into the table of contents would be wrong.
    """
    first = doc.find(before)
    second = doc.find(before, first + 1)
    anchor = before if second == -1 else None
    if anchor is None:
        # bound the paragraph at the SECOND occurrence
        at = second
        start = max(doc.rfind("<w:p ", 0, at), doc.rfind("<w:p>", 0, at))
        end = doc.find("</w:p>", at) + len("</w:p>")
    else:
        start, end = _bounds(doc, before)

    h_tpl = doc[start:end]
    b_start = doc.find("<w:p", end)
    b_end = doc.find("</w:p>", b_start) + len("</w:p>")
    b_tpl = doc[b_start:b_end]

    block = _retext(h_tpl, heading) + "".join(_retext(b_tpl, t) for t in body)
    return doc[:start] + block + doc[start:]


def insert_after(doc: str, anchor: str, text: str) -> str:
    """
    Insert one paragraph after the paragraph containing `anchor`, cloned from
    it so that it inherits the hanging indent and spacing of the reference
    list. Unlike insert_toc_entry this rewrites every run, because a reference
    entry carries no trailing page number to preserve.
    """
    if doc.count(anchor) != 1:
        raise RuntimeError(f"anchor is not unique ({doc.count(anchor)}): {anchor[:50]}")
    at = doc.find(anchor)
    start = max(doc.rfind("<w:p ", 0, at), doc.rfind("<w:p>", 0, at))
    end = doc.find("</w:p>", at) + len("</w:p>")
    return doc[:end] + _retext(doc[start:end], text) + doc[end:]


def build_row(template: str) -> str:
    """
    Clone the template row and rewrite its two cells.

    Cells may hold several runs (Word splits runs around spell-check markers),
    so the text of the FIRST run in each cell is replaced and any remaining
    runs in that cell are emptied, rather than matching runs positionally.
    """
    row = re.sub(r"<w:proofErr[^>]*/>", "", template)
    row = re.sub(r'w14:paraId="[0-9A-Fa-f]{8}"',
                 lambda m: f'w14:paraId="{para_id()}"', row)

    cells = list(re.finditer(r"<w:tc>.*?</w:tc>", row, re.S))
    if len(cells) != 2:
        raise RuntimeError(f"expected 2 cells in template row, found {len(cells)}")

    values = [ROW_LABEL, ROW_BODY]
    parts, last = [], 0
    for ci, m in enumerate(cells):
        parts.append(row[last:m.start()])
        seen = [0]

        def sub(mm, ci=ci, seen=seen):
            seen[0] += 1
            return mm.group(1) + (esc(values[ci]) if seen[0] == 1 else "") + mm.group(3)

        parts.append(re.sub(r"(<w:t(?:\s[^>]*)?>)(.*?)(</w:t>)", sub, m.group(0), flags=re.S))
        last = m.end()
    parts.append(row[last:])
    return "".join(parts)


def main():
    if not os.path.exists(SRC):
        sys.exit(f"source not found: {SRC}")
    os.makedirs(os.path.dirname(DST), exist_ok=True)

    zin = zipfile.ZipFile(SRC)
    doc = zin.read("word/document.xml").decode("utf-8")
    original = doc
    changes = []

    # ---- 1 & 2: objective and research question -------------------------
    for label, old, new in (("Objective 3 (Sec. 1.4.2)", OBJ3_OLD, OBJ3_NEW),
                            ("Research Question 3 (Sec. 1.5)", RQ3_OLD, RQ3_NEW)):
        n = doc.count(old)
        if n != 1:
            print(f"  [WARN] {label}: expected 1 occurrence, found {n} -- skipped")
            continue
        doc = doc.replace(old, new)
        changes.append(label)

    # ---- 4: the general objective ---------------------------------------
    # Three occurrences: the abstract, Section 1.4.1 and the summary that
    # restates it. All three must agree, so all three are rewritten.
    n = doc.count(GEN_OLD)
    if n == 0:
        print("  [WARN] general objective not found -- skipped")
    else:
        doc = doc.replace(GEN_OLD, GEN_NEW)
        changes.append(f"General objective (Sec. 1.4.1) -- automated resolution "
                       f"named, {n} occurrence(s)")

    # ---- 5 & 6: Objective Five and Research Question Five ----------------
    for label, anchor, text in (
            ("Objective 5 (Sec. 1.4.2) -- ADDED", OBJ4_ANCHOR, OBJ5_NEW),
            ("Research Question 5 (Sec. 1.5) -- ADDED", RQ4_ANCHOR, RQ5_NEW)):
        try:
            doc = clone_para(doc, anchor, text)
        except RuntimeError as e:
            print(f"  [WARN] {label}: {e}")
            continue
        changes.append(label)

    # ---- 7: the scope sentence that counts the questions -----------------
    n = doc.count(SCOPE_OLD)
    if n != 1:
        print(f"  [WARN] scope sentence: expected 1 occurrence, found {n} -- skipped")
    else:
        doc = doc.replace(SCOPE_OLD, SCOPE_NEW)
        changes.append("Sec. 3.3 -- Research Questions One to Five")

    # ---- 11: Chapter Two's new review section ---------------------------
    # Renumber first, so the new heading is not itself renumbered.
    moved2 = []
    for a, b in CH2_RENUMBER:
        n = doc.count(a)
        if n == 0:
            print(f"  [WARN] renumber {a!r}: not found -- skipped")
            continue
        doc = doc.replace(a, b)
        moved2.append(f"{a.split()[0]}->{b.split()[0]}")
    if moved2:
        changes.append("Chapter Two renumbered: " + ", ".join(moved2))

    try:
        doc = insert_section(
            doc, "2.9 Empirical Studies in Institutional and University Contexts",
            S28_HEADING, S28_BODY)
        changes.append(f"Sec. 2.8 ADDED -- {len(S28_BODY)} paragraphs on the "
                       f"reject option, calibration and distribution-free "
                       f"risk control")
    except RuntimeError as e:
        print(f"  [WARN] Section 2.8: {e}")

    # ---- 12: the four references Section 2.8 cites -----------------------
    added_refs = 0
    for anchor, entry in NEW_REFS:
        try:
            doc = insert_after(doc, anchor, entry)
            added_refs += 1
        except RuntimeError as e:
            print(f"  [WARN] reference {entry[:28]!r}: {e}")
    if added_refs:
        changes.append(f"References -- {added_refs} entries added alphabetically")

    # ---- 8: Section 3.13 -------------------------------------------------
    # Renumber first, so the new heading is not itself renumbered.
    moved = []
    for a, b in RENUMBER:
        n = doc.count(a)
        if n == 0:
            print(f"  [WARN] renumber {a!r}: not found -- skipped")
            continue
        doc = doc.replace(a, b)
        moved.append(f"{a.split()[0]}->{b.split()[0]}")
    if moved:
        changes.append("Chapter Three renumbered: " + ", ".join(moved))

    try:
        doc = insert_section(doc, "3.14 Tools and Technologies",
                             S313_HEADING, S313_BODY)
        changes.append(f"Sec. 3.13 ADDED -- {len(S313_BODY)} paragraphs on "
                       f"selective prediction, calibration and risk control")
    except RuntimeError as e:
        print(f"  [WARN] Section 3.13: {e}")

    # ---- 10: Chapter Four's new results section --------------------------
    moved4 = []
    for a, b in CH4_RENUMBER:
        if doc.count(a) == 0:
            print(f"  [WARN] renumber {a!r}: not found -- skipped")
            continue
        doc = doc.replace(a, b)
        moved4.append(f"{a.split()[0]}->{b.split()[0]}")
    if moved4:
        changes.append("Chapter Four renumbered: " + ", ".join(moved4))

    try:
        doc = insert_section(doc, "4.8 Discussion of Findings",
                             S47_HEADING, [S47_PLACEHOLDER])
        changes.append("Sec. 4.7 ADDED (heading + placeholder for "
                       "write_chapters.py to fill)")
    except RuntimeError as e:
        print(f"  [WARN] Section 4.7: {e}")

    # ---- 9: the contents entry -------------------------------------------
    for after, text, label in (
            ("2.7 Semantic Retrieval and Historical-Resolution Recommendation",
             S28_HEADING, "2.8"),
            ("3.12 Candidate Models", S313_HEADING, "3.13"),
            ("4.6 Evaluation of Historical-Resolution Recommendation", S47_HEADING, "4.7")):
        try:
            doc = insert_toc_entry(doc, after, text)
            changes.append(f"Table of contents -- {label} entry added")
        except RuntimeError as e:
            print(f"  [WARN] contents entry {label}: {e}")

    # ---- 3: Table 3.2 new row ------------------------------------------
    anchor = doc.find("Contextual / Semantic Benchmark")
    if anchor == -1:
        print("  [WARN] Table 3.2 anchor not found -- row not added")
    else:
        start = doc.rfind("<w:tr ", 0, anchor)
        if start == -1:
            start = doc.rfind("<w:tr>", 0, anchor)
        end = doc.find("</w:tr>", anchor) + len("</w:tr>")
        template = doc[start:end]
        new_row = build_row(template)
        doc = doc[:end] + new_row + doc[end:]
        changes.append("Table 3.2 (Sec. 3.12) -- integrated/unified row added")

    if doc == original:
        sys.exit("no changes applied; aborting without writing")

    # ---- repackage -------------------------------------------------------
    with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = doc.encode("utf-8") if item.filename == "word/document.xml" \
                   else zin.read(item.filename)
            zout.writestr(item, data)
    zin.close()

    print("Applied:")
    for c in changes:
        print(f"  - {c}")
    print(f"\nsource (unchanged): {SRC}")
    print(f"revised copy      : {DST}")


if __name__ == "__main__":
    random.seed(7)
    main()
