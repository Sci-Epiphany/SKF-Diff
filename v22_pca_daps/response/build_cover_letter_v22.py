"""Build the V22 cover letter."""
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Cover_Letter_V22.docx"


def main():
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, attr, Inches(1))
    styles = doc.styles
    for name in ("Normal", "Title"):
        styles[name].font.name = "Times New Roman"
        styles[name]._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    styles["Normal"].font.size = Pt(12)
    styles["Normal"].paragraph_format.line_spacing = 1.1
    styles["Normal"].paragraph_format.space_after = Pt(10)
    styles["Title"].font.size = Pt(16)
    styles["Title"].font.color.rgb = RGBColor(0, 0, 0)
    for border in styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    title = doc.add_paragraph(style="Title")
    title.add_run("Cover Letter")

    doc.add_paragraph("11 December 2026")
    doc.add_paragraph("Editor-in-Chief\nNeurocomputing")
    doc.add_paragraph(
        "Dear Editor,\n\n"
        "We submit the V22 revision of NEUCOM-D-26-19575, entitled "
        "\"PCA-Guided Dual-Branch Decoupled Annealing Posterior Sampling for Blind "
        "Spatially Variant Image Deblurring.\""
    )
    doc.add_paragraph(
        "We agree with the concern that the previous R1 version exceeded the scope of a "
        "revision. V22 restores DB-DAPS as the main inference framework. The image branch, "
        "dual-branch decoupled annealing, EFF likelihood, and coupled image-field correction "
        "remain active. Only the full-field FKNet kernel denoiser is replaced by an "
        "observation-conditioned root-PCA/residual clean-field center."
    )
    doc.add_paragraph(
        "The revision adds matched DB-DAPS/PCA, field-representation, residual, moment, "
        "fixed-field, blockwise, and grid experiments. It also adds a two-seed 4x4/8x8/16x16 "
        "grid-specific retraining study, a 100-case grid and boundary mismatch study, support "
        "and centroid perturbations, three inference seeds, and one clearly identified "
        "cross-domain diagnostic. Direct field, centroid, moment, operator, runtime, and memory "
        "metrics are reported."
    )
    doc.add_paragraph(
        "We retain results unfavorable to a broad superiority claim. Image-quality changes are "
        "small, centroid improvement is not significant, final field refinement is weak at the "
        "inherited kernel step size, and discontinuous fields are over-smoothed. The 8x8 setting "
        "is presented as the best validated compromise in the reduced grid study, not as a "
        "universal physical grid."
    )
    doc.add_paragraph(
        "A complete point-by-point response, V22 supplement, source archive, and rendered "
        "manuscript are included. The source archive preserves the V22 implementation and "
        "audited summaries without redistributing restricted third-party weights or images."
    )
    doc.add_paragraph(
        "We confirm that this work is original, has not been published previously, and is not "
        "under consideration elsewhere. All authors have approved this submission."
    )
    doc.add_paragraph("Sincerely,")
    doc.add_paragraph("Suining Gao and co-authors\nNingxia University")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)


if __name__ == "__main__":
    main()
