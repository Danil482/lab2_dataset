"""Build the Lab 2 Word report from the local run summary, if available."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from results_summary import METHODS, RELEASE_COUNTS


ROOT = Path(__file__).resolve().parent
RELEASE = "https://github.com/Danil482/lab2_dataset"
RESULT_FILES = (
    ("metrics.csv", "Final validation and test metrics for all ten models."),
    ("trials.csv", "Settings, checkpoints, and validation scores for every run."),
    ("learning_curves.csv", "The points and percentile bounds used in the graphs."),
    ("budget_metrics.csv", "Metrics and error costs for different shortlist sizes."),
    ("metrics.json", "Detailed metrics, data counts, and software versions."),
    ("predictions/", "One score file per model. The selected model's scores are in solution.csv."),
    ("plots/", "The five validation graphs shown in point 4."),
    ("README.md", "A summary with links to the outputs."),
)
METRICS = (
    ("ROC-AUC", "How often a replier scores above someone who stayed silent in the same campaign. This is the lab's main metric.",
     "Always saying ‘no reply’ gives 97.65% accuracy on the full release but an AUC of 0.50 with equal scores.",
     "If the only replier ranks 11th out of 100, AUC is about 0.90 and the top ten contain zero replies."),
    ("AP", "Rewards repliers near the top. We weight campaign AP by the number of replies.",
     "With the only replier at rank 11, AUC is about 0.90. AP is about 0.09 and shows the low rank.",
     "Repliers at ranks 1 and 61 give higher AP than repliers at ranks 7 and 8. The second list finds more repliers in its top ten."),
    ("F1", "Balances precision and recall at a fixed shortlist size.",
     "Precision is 100% if the one person we choose replies, even if we miss nine other repliers.",
     "F1 weights precision and recall equally. A missed reply can cost much more than a wasted contact."),
    ("Reply rate", "Shows how rare replies are in each split.",
     "A 98% accuracy score looks high until we see that only 2% of people replied.",
     "Every model has the same reply rate on the same split, even if their rankings differ."),
    ("Accuracy", "Counts correct positive and negative decisions.",
     "F1 can stay the same when one model correctly rules out many more people on a larger set.",
     "With 2% replies, saying ‘no reply’ for everyone gives 98% accuracy and finds zero repliers."),
)
MODEL_DETAILS = {
    "baseline": "Boosted trees use counts and lead fields. This is the course reference.",
    "followers": "Sorts by follower count to show how much one feature can do.",
    "ranker_tabular": "Uses numbers and categories. PairLogit trains the trees to put repliers above non-repliers in the same campaign.",
    "ranker_text": "Tests whether message length, quotes, and word overlap with profiles and posts help.",
    "ranker_overlap": "Adds common-word counts, Jaccard similarity, and extra weight for rare common words.",
    "classifier_text": "Uses the same inputs as the text-feature ranker. Tests predicting each person's label with LogLoss.",
    "ranker_semantic": "Uses frozen multilingual E5 embeddings to find texts about the same topic.",
    "sparse_text": "A linear model learns from word and character features by comparing repliers with non-repliers.",
    "baseline_sparse": "Blends campaign ranks with weights 75% and 25% to see whether word features help the baseline.",
    "ensemble": "Blends baseline, text CatBoost, and TF-IDF ranks with weights 35%, 50%, and 15%.",
}
PLOTS = (
    ("roc_auc", "ROC-AUC on validation"),
    ("ap", "Average precision on validation"),
    ("f1", "F1 at the top 10% on validation"),
    ("reply_rate", "Reply rate on validation"),
    ("accuracy", "Accuracy at the top 10% on validation"),
)


def hyperlink(paragraph, label, url) -> None:
    relationship = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "244A74")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.extend([color, underline])
    value = OxmlElement("w:t")
    value.text = label
    run.extend([properties, value])
    link.append(run)
    paragraph._p.append(link)


def configure(document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    for name, size in (("Normal", 12), ("List Bullet", 12), ("Title", 19), ("Heading 1", 15)):
        style = document.styles[name]
        style.font.name = "Times New Roman"
        fonts = style.element.get_or_add_rPr().rFonts
        for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
            fonts.attrib.pop(qn(f"w:{attribute}"), None)
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string("000000")
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.space_after = Pt(6)
    for border in document.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    document.styles["Heading 1"].paragraph_format.space_before = Pt(12)
    document.core_properties.title = "Lab 2. Reply Prediction in Kairos Outreach"
    document.core_properties.author = ""
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page_number = OxmlElement("w:fldSimple")
    page_number.set(qn("w:instr"), "PAGE")
    footer._p.append(page_number)


def table(document, headings, data, widths, *, numeric=()) -> None:
    output = document.add_table(rows=0, cols=len(headings))
    output.style = "Table Grid"
    output.autofit = False
    for column, width in zip(output.columns, widths):
        column.width = Inches(width)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        line = OxmlElement(f"w:{edge}")
        line.set(qn("w:val"), "single")
        line.set(qn("w:sz"), "4")
        line.set(qn("w:color"), "D9D9D9")
        borders.append(line)
    output._tbl.tblPr.append(borders)
    for index, values in enumerate([headings, *data]):
        row = output.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if index == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for col, value in enumerate(values):
            cell = row.cells[col]
            cell.width = Inches(widths[col])
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT if col in numeric else WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.space_after = Pt(3)
            paragraph.paragraph_format.keep_with_next = index == 0
            run = paragraph.add_run(str(value))
            run.font.name = "Times New Roman"
            run.font.size = Pt(11)
            run.bold = index == 0
            if index == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "ECEFF2")
                cell._tc.get_or_add_tcPr().append(shading)


def write_vision_conclusions(doc, experiment: dict) -> None:
    encoding = experiment["encoding"]
    selected = experiment["selected_visual_model"]
    components = selected.rsplit("_", 1)[-1]
    val = experiment["metrics"]["val"]["all"]
    test = experiment["metrics"]["test"]["all"]
    with_images = experiment["metrics"]["test"]["with_images"]
    caption = doc.add_paragraph(style="List Bullet")
    caption.add_run("Image experiment. Frozen ")
    hyperlink(caption, "DINOv2-small", "https://huggingface.co/facebook/dinov2-small")
    caption.add_run(
        f" encoded {encoding['images_encoded']:,} images from recipients' own posts before first contact. "
        "We averaged image vectors within each post and then across a person's posts. "
        f"PCA was fit on train people only. We tried 16 and 32 components and picked {components} on validation. "
        "All variants used the same CatBoost settings."
    )
    caption.paragraph_format.keep_with_next = True
    rows = [
        (title, f"{val['auc'][name]:.4f}", f"{test['auc'][name]:.4f}", f"{with_images['auc'][name]:.4f}")
        for name, title in (("text_only", "Text CatBoost"), ("text_plus_image_presence", "Text + image flag"),
                            (selected, "Text + image flag + DINOv2"))
    ]
    table(doc, ("Features", "Val AUC", "Test AUC", "Test AUC with images"), rows,
          (2.60, 0.95, 0.95, 2.00), numeric=(1, 2, 3))
    for label, scope in (("All test rows", test), ("Test rows with images", with_images)):
        gap = scope["delta_vs_text"][selected]
        low, high = gap["ci95"]
        visual_gap = scope["visual_delta_vs_presence"]
        visual_low, visual_high = visual_gap["ci95"]
        doc.add_paragraph(
            f"{label} ({scope['rows']:,} rows, {scope['comparable_campaigns']} comparable campaigns). "
            f"DINOv2 changed AUC by {gap['auc_delta']:+.4f} against text alone (95% interval {low:+.4f} to {high:+.4f}) "
            f"and by {visual_gap['auc_delta']:+.4f} against the image flag model "
            f"({visual_low:+.4f} to {visual_high:+.4f}).", style="List Bullet",
        )
    if all(scope["visual_delta_vs_presence"]["ci95"][0] <= 0 <= scope["visual_delta_vs_presence"]["ci95"][1]
           for scope in (test, with_images)):
        doc.add_paragraph("Both intervals against the image flag include zero. The test did not show a clear AUC gain "
                          "from the image content. See results/vision_metrics.csv for the scores.", style="List Bullet")


def write_report(output: Path, metrics: dict | None, results: Path = ROOT / "results") -> None:
    doc = Document()
    configure(doc)
    doc.add_paragraph("Lab 2. Reply Prediction in Kairos Outreach", "Title")
    doc.add_heading("0. Results folder", level=1)
    table(doc, ("File in results/", "What it contains"), RESULT_FILES, (1.65, 4.85))

    doc.add_heading("1. Metrics", level=1)
    table(doc, ("Metric", "What it captures", "Where another metric struggles", "Where this metric struggles"),
          METRICS, (0.80, 1.65, 2.0, 2.05))
    for note in (
        "Shortlist. For F1 and accuracy, we pick the top 10% in each campaign and round up.",
        "Precision and recall. Precision is the share of selected people who replied. Recall is the share of all repliers we selected.",
        "Error costs. We compare 10 × FP + FN and FP + 10 × FN. The costs come from Tutorial 4, Q4(e).",
    ):
        doc.add_paragraph(note, style="List Bullet")

    doc.add_heading("2. Models", level=1)
    validation = metrics["validation"] if metrics else {}
    test = metrics["test"] if metrics else {}
    test_models = test.get("models", {})
    rows = [(METHODS[name], MODEL_DETAILS[name],
             f"{validation[name]['auc']:.4f}" if name in validation else "—",
             f"{test_models[name]['auc']:.4f}" if name in test_models else "—") for name in METHODS]
    table(doc, ("Model", "What it does and why", "Val AUC", "Test AUC"), rows, (1.65, 3.35, 0.75, 0.75), numeric=(2, 3))

    doc.add_heading("3. How we trained and tested", level=1)
    counts = metrics["data_counts"] if metrics else RELEASE_COUNTS
    for note in (
        "Goal. Rank recipients within each campaign by their chance of replying in 60 days.",
        f"Data. The fixed split by person has {counts['train']['pairs']:,} train, {counts['val']['pairs']:,} validation, and "
        f"{counts['test']['pairs']:,} test rows.",
        "Training. Models, TF-IDF, and rare-word weights were fit on train. Pairwise training used up to 64 sampled non-repliers from the same campaign per replier.",
        "Tuning. We tried 18 settings per CatBoost at 75 trees, six at 225, and two at 450. We kept the run and checkpoint with the highest validation AUC. The linear model tried five values of C.",
        "Final test. We kept one version per variant and chose the winner by validation AUC. Then we scored the final versions on test.",
    ):
        doc.add_paragraph(note, style="List Bullet")
    if metrics and counts == RELEASE_COUNTS:
        for note in (
            "Lab check. All three core volumes matched the published SHA-256 hashes. The text subset covers 27,495 pairs, 647 replies, and 85 campaigns.",
            "Lab check. We verified the split, profile and post files, and message plans. We reproduced the baseline and checked the scores using evaluate.py.",
            "Lab check. The full release checker requires campaign templates and media. We verified the text and table subset separately.",
        ):
            doc.add_paragraph(note, style="List Bullet")
    p = doc.add_paragraph(style="List Bullet")
    hyperlink(p, "Kairos Outreach release instructions", RELEASE + "#get-the-data")

    doc.add_heading("4. Conclusions", level=1)
    if metrics:
        selected = metrics["selected"]
        winner = test["selected"]
        gap = test["delta"]
        lo, hi = gap["ci95"]
        doc.add_paragraph(
            f"{METHODS[selected]} won on validation with AUC {validation[selected]['auc']:.4f}. It scored {winner['auc']:.4f} "
            f"on test, compared with {test['baseline']['auc']:.4f} for the baseline.", style="List Bullet",
        )
        doc.add_paragraph(
            f"The test gap was {gap['auc_delta']:+.4f}. The middle 95% of the paired differences from 1,000 campaign "
            f"resamples ran from {lo:+.4f} to {hi:+.4f}."
            + (" The result is compatible with a zero gap." if lo <= 0 <= hi else ""), style="List Bullet",
        )
        top = winner.get("top_10_pct")
        if top:
            doc.add_paragraph(f"The selected model's test shortlist had {top['precision']:.1%} precision and "
                              f"{top['recall']:.1%} recall.", style="List Bullet")
        if test_models:
            best_test = max(test_models, key=lambda name: test_models[name]["auc"])
            if best_test != selected:
                doc.add_paragraph(
                    f"{METHODS[best_test]} scored highest on test ({test_models[best_test]['auc']:.4f}). "
                    f"Its validation AUC was {validation[best_test]['auc']:.4f}. The final choice was made on validation.",
                    style="List Bullet",
                )
        comparison = metrics.get("pairlogit_vs_logloss")
        if comparison:
            delta = comparison["test"]
            low, high = delta["ci95"]
            doc.add_paragraph(
                "PairLogit vs. LogLoss. Both CatBoost models used the same text features and search grid. "
                f"PairLogit led on validation ({validation['ranker_text']['auc']:.4f} vs. "
                f"{validation['classifier_text']['auc']:.4f}). LogLoss led on test "
                f"({test_models['classifier_text']['auc']:.4f} vs. {test_models['ranker_text']['auc']:.4f}).",
                style="List Bullet",
            )
            doc.add_paragraph(
                f"The paired test gap (PairLogit minus LogLoss) was {delta['auc_delta']:+.4f}, "
                f"with a 95% interval from {low:+.4f} to {high:+.4f}. "
                + ("The interval includes zero, so the advantage of either approach is unclear. " if low <= 0 <= high else "")
                + "The models were tuned separately, so this compares the two tuned setups.", style="List Bullet",
            )
        if test_models:
            tabular = test_models["ranker_tabular"]["auc"]
            basic_text = test_models["ranker_text"]["auc"]
            word_overlap = test_models["ranker_overlap"]["auc"]
            semantic = test_models["ranker_semantic"]["auc"]
            blend = test_models["baseline_sparse"]
            blend_low, blend_high = blend["delta_vs_baseline"]["ci95"]
            for note in (
                f"Basic text features. Adding them to tabular CatBoost raised test AUC from {tabular:.4f} to {basic_text:.4f}.",
                f"Text similarity. Extra word overlap raised test AUC to {word_overlap:.4f} but lowered validation AUC. "
                f"Adding E5 lowered AUC on both splits, with {semantic:.4f} on test.",
                f"Model blends. Baseline plus TF-IDF reached {blend['auc']:.4f} on test. The 95% interval for its gain "
                f"over baseline was {blend_low:+.4f} to {blend_high:+.4f}. Adding text CatBoost raised validation AUC "
                f"but lowered test AUC to {test_models['ensemble']['auc']:.4f}.",
                f"Followers alone gave {test_models['followers']['auc']:.4f} on test, below the official baseline.",
            ):
                doc.add_paragraph(note, style="List Bullet")
        analysis_path = results / "conclusions.json"
        if analysis_path.is_file():
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
            campaigns = analysis["blend_by_campaign"]
            val_campaigns, test_campaigns = campaigns["val"], campaigns["test"]
            doc.add_paragraph(
                f"TF-IDF blend by campaign. On test, it improved {test_campaigns['improved']} campaigns, worsened "
                f"{test_campaigns['worsened']}, and tied {test_campaigns['tied']}. On validation, the counts were "
                f"{val_campaigns['improved']}, {val_campaigns['worsened']}, and {val_campaigns['tied']}.",
                style="List Bullet",
            )
            doc.add_paragraph(
                f"The three test campaigns with the most reply vs. no-reply comparisons made up "
                f"{test_campaigns['comparison_share_top_three_by_size']:.0%} of all comparisons. After removing them, the AUC gain was "
                f"{test_campaigns['pooled_auc_delta_without_top_three_by_size']:+.4f}. The three biggest contributors "
                f"accounted for {test_campaigns['positive_gain_share_top_three_by_contribution']:.0%} of the total gain before counting losses. "
                "See results/campaign_blend.csv for the breakdown.", style="List Bullet",
            )
            caption = doc.add_paragraph(
                "Matched loss comparison. We used the same text features, depth, tree count, learning rate, and L2 for "
                "both losses within each run. The two settings came from the original validation choices.",
                style="List Bullet",
            )
            caption.paragraph_format.keep_with_next = True
            matched_rows = []
            for entry in analysis["matched_objectives"]:
                settings = entry["settings"]
                val_loss, test_loss = entry["val"], entry["test"]
                low, high = test_loss["ci95"]
                matched_rows.append((
                    f"{settings['depth']} / {settings['iterations']}",
                    f"{val_loss['pairlogit_auc']:.4f} / {val_loss['logloss_auc']:.4f}",
                    f"{test_loss['pairlogit_auc']:.4f} / {test_loss['logloss_auc']:.4f}",
                    f"{test_loss['auc_delta']:+.4f}\n[{low:+.4f}, {high:+.4f}]",
                ))
            table(doc, ("Depth / trees", "Val AUC\nPairLogit / LogLoss", "Test AUC\nPairLogit / LogLoss",
                        "Test gap and 95% CI\nPairLogit minus LogLoss"),
                  matched_rows, (1.05, 1.65, 1.65, 2.15), numeric=(1, 2, 3))
            if all(entry["test"]["ci95"][0] <= 0 <= entry["test"]["ci95"][1]
                   for entry in analysis["matched_objectives"]):
                doc.add_paragraph(
                    "Both test intervals include zero. These matched runs show no clear AUC advantage for either loss.",
                    style="List Bullet",
                )
        vision_path = results / "vision_experiment.json"
        if vision_path.is_file():
            write_vision_conclusions(doc, json.loads(vision_path.read_text(encoding="utf-8")))
    else:
        doc.add_paragraph("Training results are pending.", style="List Bullet")

    doc.add_paragraph(
        "Dots show the selected checkpoints. The bands cover the 2.5th to 97.5th bootstrap percentiles. "
        "The reply rate stays flat because the validation labels stay the same.", style="List Bullet",
    )
    for filename, caption in PLOTS:
        path = results / "plots" / f"{filename}.png"
        if path.is_file():
            label = doc.add_paragraph(caption, style="List Bullet")
            label.paragraph_format.keep_with_next = True
            picture = doc.add_paragraph()
            picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
            picture.add_run().add_picture(str(path), width=Inches(6.35))
    doc.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, help="defaults to results/metrics.json when present")
    parser.add_argument("--output", type=Path, default=ROOT / "REPORT.docx")
    args = parser.parse_args()
    metrics_path = args.metrics or ROOT / "results" / "metrics.json"
    metrics = None
    if args.metrics is not None or metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    write_report(args.output, metrics, metrics_path.parent)


if __name__ == "__main__":
    main()
