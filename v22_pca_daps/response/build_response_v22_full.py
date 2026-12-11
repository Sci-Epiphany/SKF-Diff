"""Build the complete V22 point-by-point response document."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_response_docx import (  # noqa: E402
    add_bullet,
    add_footer_page_number,
    add_heading,
    add_table,
)


COMMENT_MASTER = (
    HERE.parents[1]
    / "paper_editorial_20261113_innovation_v21"
    / "delivery/Source/Response/V21_RESPONSE_MASTER.json"
)
OUTPUT = HERE / "Response_to_Reviewers_V22_Full.docx"


R = {
    ("1", 1): """We revised the Introduction and related work to distinguish camera motion, depth-dependent defocus, field-dependent optical aberration, and atmospheric turbulence. The method estimates a combined normalized intensity field, not separable motion, defocus, or individual aberration coefficients. The Discussion now limits the claim to the evaluated smooth and moderately varying blur constructions. The restored DB-DAPS framing and the new discontinuous-field test make this limitation explicit rather than implying universal aberration decomposition.""",
    ("1", 2): """The earlier Wiener-process description is no longer used as the method or data-generation explanation. The current image prior uses the fixed VP-SDE marginals, and the supplement specifies the Euler/ODE levels, correction schedule, EFF support, exposure sampling, trajectory centering, pixel displacement, and rasterization used for synthetic fields. This separates a dimensionless standard-normal draw from the actual image-space process.""",
    ("1", 3): """We completed a grid-specific retraining study at 4x4, 8x8, and 16x16. Two seeds per grid use 1,000 matched optimizer steps and 50 fixed cases. The 8x8 field is most accurate in direct PSF L1. The 4x4 model has a lower operator residual but larger kernel error, while 16x16 degrades under the same budget and raises peak memory. The supplement also gives the conditional interpolation bound. This is a retraining of a grid-specific residual head on a frozen observation pyramid, not a full retraining of every predictor component, and it does not establish a universal grid for coma.""",
    ("1", 4): """The original LSUN comparison and the new matched studies are now separated explicitly. The new sampler table uses nine frozen cases, the same image prior, seed, outer schedule, correction budget, and EFF setting for every variant. We retain unfavorable centroid and image-quality results. The blockwise result is marked as favorable operator matching, not general superiority. No table mixes the two protocols.""",
    ("1", 5): """We added three inference seeds for one case in each of defocus, camera shake, and rotation. Image PSNR standard deviations are 1.04, 0.43, and 0.74 dB for both DB-DAPS and PCA-DAPS, identifying the shared image branch as the principal source of variation. The field predictor is deterministic. We also added two independent training seeds for each grid and paired confidence intervals for field and sampler comparisons. We do not claim that these checks replace a larger multi-seed benchmark.""",
    ("1", 6): """Equation (1) now defines the observation, image, kernel field, noise variable, and operator separately. The supplement adds a notation table covering dimensions, indices, distributions, schedules, projections, and physical moments. The same notation is used in the equations, algorithm, and experiment tables.""",
    ("1", 7): """The manuscript was reorganized and edited for directness. The sentence identified by the reviewer was removed. The Introduction now states the inverse problem and contribution before the literature review, and the Discussion states the evidence boundary in plain language.""",
    ("1", 8): """Each named architecture and method now has its own citation. We also separate direct restoration networks, explicit operator estimators, diffusion inverse solvers, and spatially varying blur models so that one citation is not used as a proxy for a whole category.""",
    ("1", 9): """The qualitative figures now use enlarged regions, consistent display scaling, and less dense labels. The new grid/discontinuity figure is separate from the qualitative image panels so that its axes and comparisons remain readable at print size.""",
    ("1", 10): """The V22 source archive includes the model, sampler, experiment runners, summaries, and manuscript figures. The public repository link is retained, and the submission package provides the V22 source directly. The release does not include third-party pretrained weights or source images that are subject to separate licenses.""",
    ("2", 1): """The V22 design isolates the components that remain in DB-DAPS from the one component that changes. DB-DAPS with FKNet is compared with PCA-DAPS, PCA-only, free and constrained residuals, fixed predicted field, moment regularization, and blockwise versus overlapping EFF. Joint image and field updates remain active in every sampler variant. The results show that most reblurring and direct-field improvement comes from the PCA field center, not from an unmeasured new sampler.""",
    ("2", 2): """The grid study is now empirical as well as analytical. 4x4 is smoother but less accurate in direct field recovery; 8x8 is the best validated compromise; 16x16 degrades under the matched training budget. The grid/interpolation mismatch test also reports severe residual increases when a predicted 8x8 field is inserted into another operator grid. Rapidly varying fields remain a limitation.""",
    ("2", 3): """We report wall-clock time and peak allocated GPU memory for each sampler variant and for grid training. The PCA variants remain approximately as slow as DB-DAPS, so the revision does not claim an efficiency gain. Main costs are the image ODE, overlapping EFF corrections, and repeated network evaluation. Megapixel and 512x512 inference remain untested.""",
    ("2", 4): """Related work now covers recent frequency-guided diffusion restoration, progressive multi-frequency warping, recent blind diffusion solvers, and modern spatially varying deblurring. The comparison to DB-DAPS is stated by operator representation and inference assumptions rather than by a cross-benchmark numerical ranking.""",
    ("2", 5): """We improved figure readability and retained synthetic enlargements of textured and strongly blurred regions. The real-image section reports no-reference scores only as supporting evidence. It does not claim that improved NIQE, BRISQUE, or PI proves faithful detail generation because no paired sharp references are available.""",
    ("3", 1): """The abstract was corrected to say that the method estimates a blockwise field on a nominal 8x8 node grid, not a pixel-wise dense PSF. It also states that the field is a normalized intensity kernel and reports the evidence scope. Claims about neighbouring-kernel correlation were replaced by measured moment continuity and direct field errors.""",
    ("3", 2): """The Introduction now separates camera motion with depth, defocus/optical aberration, and turbulence, and explains their different smoothness, support, and physical assumptions. It motivates operator recovery for diagnostics and reblurring. The evaluation-design contributions are no longer presented as methodological novelty.""",
    ("3", 3): """Related work now discusses frequency-guided posterior sampling, recent motion deblurring priors, physics-informed blur learning, and blind computational aberration correction. DB-DAPS is positioned as an explicit blockwise field method, with its clean-space likelihood approximation and discontinuity limitations stated directly.""",
    ("3", 4): """The prior factorization is identified as an approximation. The Discussion states that image texture changes kernel identifiability and that simplex normalization does not resolve shift or support ambiguity. A first- and second-moment regularizer and a one-pixel centroid perturbation test were added. Measurement noise is limited to the sampled quantization/noise construction; signal-dependent and colored-noise robustness remains untested.""",
    ("3", 5): """We retained the clean-space derivation and did not claim an exact conditional score identity. The sampler trace now reports the measurement residual by outer level: the nine-case mean MSE is 0.2693, 0.2764, 0.2773, 0.2777, and 0.2777 from the first to the final level. It does not decrease monotonically, which is an empirical caveat rather than a justification of exact conditioning. The supplement specifies the fixed prior, schedule, and network evaluations. A general theoretical error bound and alternative ODE-solver comparison are not claimed.""",
    ("3", 6): """We added matched overlapping-EFF versus blockwise comparisons and an operator-grid mismatch study. The discontinuity test shows that the predictor over-smooths abrupt changes: reference boundary moment jump 7.054 versus predicted 0.191. We did not complete the full non-overlap/25/50/75 overlap and linear/Hann/cosine matrix; the response and supplement do not claim otherwise. The numerical operator equivalence at 8x8 is checked against the inherited implementation.""",
    ("3", 7): """The image and kernel states remain coupled through the shared EFF likelihood during Gauss-Seidel correction. PCA replaces only the time-conditioned kernel denoiser. Fixed-field and matched residual variants test how much final refinement contributes. The central limitation is transparent: at the inherited 4e-9 kernel learning rate, PCA-DAPS behaves nearly like fixed-field reconstruction; larger kernel rates move the field but do not improve recovery.""",
    ("3", 8): """Sparsity is no longer used as the principal justification for the PCA field center. The moment regularizer targets centroid and covariance continuity, and the smooth-l0 baseline remains only in the original DB-DAPS sensitivity analysis. The new grid, support, and perturbation tests do not establish a defocus-specific sparsity law.""",
    ("3", 9): """FKNet is now the baseline that is replaced, rather than a component whose frequency path must dominate. We compare the full DB-DAPS FKNet baseline with PCA-only, free-residual, orthogonal, local, fixed-field, and moment variants. The full parameter-matched FKNet/U-Net factorial study requested here was not repeated because V22 narrows the claim to the PCA replacement.""",
    ("3", 10): """The fixed-grid criticism is addressed by a matched 4x4/8x8/16x16 residual-head retraining study and a separate interpolation/grid mismatch study. The 8x8 grid is best in direct PSF L1 under the reduced budget, but the 4x4 operator can have a lower response residual. We explicitly limit the result to 256x256 images and do not claim resolution invariance.""",
    ("3", 11): """The main paired benchmark remains the controlled LSUN construction. We added one frozen ImageNet-derived source as a cross-domain software check: reblur PSNR increases from 14.86 to 21.90 dB, PSF L1 decreases from 1.437 to 1.178, and centroid error worsens. This is one case, not an independent cohort. GoPro, RealBlur, REDS, MC-Blur, mixed degradation, and calibrated real PSF tests remain missing.""",
    ("3", 12): """The tables distinguish released-checkpoint baselines, same-prior diffusion baselines, and the proposed method. The new matched table uses the same prior, observation, seed, schedule, and correction budget. Published numbers are kept in a positioning table rather than mixed into the paired table. The response does not claim a cross-dataset state of the art.""",
    ("3", 13): """PSNR, SSIM, LPIPS, FID, direct kernel L1, centroid, moment continuity, and operator-response errors are reported where available. The new image set is small enough that perceptual metrics are not treated as definitive. Region- and blur-severity stratification is not complete for V22.""",
    ("3", 14): """Direct PSF L1, centroid, support truncation, coefficient noise, moment continuity, and operator-response errors are now included. Reblurring is no longer treated as a unique identification test. One-pixel centroid shift is especially damaging, and the discontinuous-field test exposes smoothing. Trajectory endpoints and orientation are not fully tabulated in V22.""",
    ("3", 15): """The real-image section now states the absence of sharp references and limits NIQE, BRISQUE, PI, and entropy to supporting no-reference evidence. No new paired real acquisition or competing-method real comparison was completed. The single ImageNet diagnostic does not substitute for that evidence.""",
    ("3", 16): """The revision reports approximately 49 s for one 256x256 PCA-DAPS case, about 45 s for DB-DAPS, and peak GPU memory around 12.25 GB for the corrected PCA sampler. Inner correction and repeated EFF gradients dominate. We do not report a 512x512 or megapixel result and do not claim efficiency improvement.""",
    ("3", 17): """Three inference seeds are now reported per representative blur family, with image standard deviations of 1.04, 0.43, and 0.74 dB. PCA field and reblur outputs are deterministic across those seeds, while DB-DAPS field outputs vary. Two training seeds are used in the grid study. Posterior uncertainty maps and five-seed coverage for every baseline remain open.""",
    ("3", 18): """The discontinuity, support, coefficient-noise, and centroid-shift tests now quantify failure behavior. The discontinuity result is unfavorable: predicted boundary moment jump is only 0.191 versus 7.054 in the reference. This is retained in the manuscript and response rather than hidden in future work. Localized hallucination residual analysis remains incomplete.""",
    ("3", 19): """The Discussion now distinguishes the controlled 256x256 evidence from real-world conclusions. It states the smooth-field bias, grid-dependence, normalized-intensity interpretation, linear color assumptions, and high-resolution limitation. The abstract and conclusion use the same scope.""",
    ("3", 20): """The Conclusion now identifies the method as accurate but computationally demanding and explicitly reports the 8x8 grid result and discontinuous-field over-smoothing. It no longer frames the evidence as broad real-world validation or parameter-free superiority.""",
    ("3", 22): """A notation table was added to the supplement. The main text defines each symbol at first use, and the algorithm uses the same dimensions and schedules as the experiment tables.""",
    ("5", 1): """The components of DB-DAPS were restored as the framework and matched ablations now separate the PCA field denoiser, residual parameterization, fixed-field reconstruction, blockwise operator, moment term, and grid. The new results expose where the gain comes from and where final kernel refinement is weak.""",
    ("5", 2): """The joint posterior and conditional correction are connected explicitly: the PCA output is a clean-field center, not a conditional score; EFF drives the coupled correction; the final field is returned by the sampler. The supplement states where the approximation is heuristic and reports outer-level measurement residuals rather than proving exactness.""",
    ("5", 3): """We agree that the original FKNet/U-Net comparison does not isolate frequency processing. In V22, FKNet is retained as the baseline and the new comparison isolates PCA versus residual field representations and grid capacity. We do not attribute the observed change to individual FKNet architecture factors.""",
    ("5", 4): """The new studies state their exact counts: 9 matched sampler cases, 63 field-ablation cases, 100 perturbation and mismatch cases, 3 inference seeds per representative family, 50 fixed cases per grid run, and 1 cross-domain diagnostic source. The underlying local-field source split contains 12,000 training images and 500 calibration images. The original LSUN benchmark remains separately identified.""",
    ("5", 5): """The 0.39 dB historical defocus difference is no longer used as a decisive result on its own. V22 reports paired intervals for the new matched comparison and retains image-quality gains that are very small. The direct field and operator evidence is presented as the main change.""",
    ("5", 6): """Related work now includes adaptive graph-regularized blind deblurring and additional modern spatially varying restoration references. The discussion explains why an explicit field imposes different assumptions from a direct graph-regularized image restoration.""",
    ("6", 1): """We added matched DB-DAPS/PCA comparisons, residual variants, moment weights, fixed versus joint field, blockwise versus overlap, grid-specific retraining, support/centroid perturbations, three inference seeds, independent-source diagnosis, and discontinuous-field tests. A full factorial experiment for every schedule and overlap/window combination is still absent and is not claimed as completed.""",
    ("6", 2): """The main framework figure now separates the DB-DAPS outer annealing, EFF likelihood, PCA clean-field center, and coupled correction. An additional implementation figure specifies the 8x8 geometry and transport into the diffusion state.""",
    ("6", 3): """The image-first update is a Gauss-Seidel choice inherited from DB-DAPS: the kernel update conditions on the current image estimate, avoiding simultaneous stale dependencies. We do not claim that this order is globally optimal. A Jacobi-versus-Gauss-Seidel factorial comparison was not completed in V22.""",
    ("6", 4): """The PCA-DAPS branch no longer relies on a universal PSF sparsity assumption. Its physical term constrains centroid and covariance continuity, while the Hamiltonian sparsity sweep remains only for the original DB-DAPS baseline. The discontinuous result shows that a continuity term can suppress real boundaries, so the main paper treats it as a weak trade-off, not a physical law.""",
    ("6", 5): """The grid part is now completed for 4x4, 8x8, and 16x16 with two seeds and matched training budgets. The overlap/window part is not fully completed; current evidence compares overlapping EFF with a blockwise operator at inference. The manuscript does not claim a full 25/50/75-overlap and linear/Hann/cosine sensitivity study.""",
    ("6", 6): """The main schedule is five outer levels, 20 inner corrections for the matched pilot, and 200 inner corrections for the original full configuration. The supplement lists the current parameter values and the source archive records every run. The full N=3/5/7 and J=25/50/100/200 sweep is not available; the response retains this limitation.""",
    ("7", 1): """Systematic matched comparisons now separate the PCA field denoiser, residual form, moment weight, fixed field, blockwise operator, and grid. DB-DAPS with FKNet remains the baseline. The original factorization of the method is restored, so the revision no longer depends on the R1 fixed-operator redesign.""",
    ("7", 2): """V22 reports one independent ImageNet-derived diagnostic and restricts the paired conclusion to the controlled source. Direct PSF, centroid, support, moment, and operator errors are now reported. A broader real or semi-real cohort with calibrated PSFs remains necessary and is stated as a limitation.""",
    ("7", 3): """We report measured runtime and peak memory and retain the negative efficiency result. PCA-DAPS is not faster than DB-DAPS in the tested configuration. The quality-runtime schedule sweep and 512x512 test are incomplete and are not presented as completed.""",
    ("7", 4): """Related work now includes KSIQA and modern image-quality assessment references. The manuscript distinguishes no-reference indicators from fidelity to a sharp reference.""",
}


def add_comment(doc, comment):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run(comment)
    run.italic = True
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(68, 68, 68)


def add_response(doc, response):
    doc.add_paragraph(response)


def build():
    comments = json.loads(COMMENT_MASTER.read_text(encoding="utf8"))["comments"]
    missing = [
        (item["reviewer"], item["number"])
        for item in comments
        if (str(item["reviewer"]), int(item["number"])) not in R
    ]
    if missing:
        raise RuntimeError(f"missing responses: {missing}")

    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, attr, Inches(1))
    add_footer_page_number(section)

    styles = doc.styles
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "List Bullet"):
        style = styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    styles["Normal"].font.size = Pt(11)
    styles["Normal"].paragraph_format.line_spacing = 1.06
    styles["Normal"].paragraph_format.space_after = Pt(5)
    styles["Title"].font.size = Pt(18)
    styles["Title"].font.color.rgb = RGBColor(0, 0, 0)
    styles["Heading 1"].font.size = Pt(15)
    styles["Heading 1"].font.color.rgb = RGBColor(0, 0, 0)
    styles["Heading 2"].font.size = Pt(11.5)
    styles["Heading 2"].font.color.rgb = RGBColor(0, 0, 0)
    for border in styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    title = doc.add_paragraph(style="Title")
    title.add_run("Response to Reviewers")
    metadata = (
        ("Manuscript", "NEUCOM-D-26-19575R1"),
        (
            "Title",
            "PCA-Guided Dual-Branch Decoupled Annealing Posterior Sampling for Blind Spatially Variant Image Deblurring",
        ),
    )
    for label, value in metadata:
        paragraph = doc.add_paragraph()
        paragraph.add_run(f"{label}: ").bold = True
        paragraph.add_run(value)

    add_heading(doc, "Response to the decision", 1)
    doc.add_paragraph(
        "We agree that the previous R1 redesign exceeded the scope of a revision of DB-DAPS. "
        "V22 restores DB-DAPS as the inference framework. The image branch, dual-branch "
        "decoupled annealing, EFF likelihood, and coupled correction remain active. Only "
        "the FKNet full-field kernel denoiser is replaced by an observation-conditioned "
        "root-PCA/residual clean-field center."
    )
    doc.add_paragraph(
        "The revision does not transplant DB-DAPS numbers into PCA-DAPS. New matched "
        "experiments use the same observations, image prior, seed, schedule, and correction "
        "budget. We report unfavorable outcomes as well as improvements: image-quality "
        "changes are small, centroid improvement is not significant, final kernel refinement "
        "is weak at the inherited step size, and discontinuous fields are over-smoothed."
    )
    for text in (
        "Matched DB-DAPS/PCA field, residual, moment, fixed-field, blockwise, and grid comparisons.",
        "Two-seed 4x4, 8x8, and 16x16 grid-specific residual-head retraining.",
        "A 100-case grid, interpolation, and discontinuous-field mismatch study.",
        "Direct PSF, centroid, moment, operator, runtime, memory, and inference-seed measurements.",
        "One independent ImageNet-derived diagnostic, clearly identified as a single case rather than a cohort.",
    ):
        add_bullet(doc, text)

    doc.add_page_break()
    add_heading(doc, "Principal matched results", 1)
    doc.add_paragraph(
        "The matched nine-case sampler study uses three defocus, three camera-shake, and "
        "three rotational cases with five outer levels and 20 inner corrections."
    )
    add_table(
        doc,
        ("Configuration", "Image PSNR", "Reblur PSNR", "PSF L1", "Centroid"),
        (
            ("DB-DAPS with FKNet", "11.2514", "15.3159", "1.6315", "1.9124"),
            ("PCA free residual", "11.2521", "20.2326", "0.9656", "1.8671"),
            ("PCA + moment 0.05", "11.2521", "20.2326", "0.9656", "1.8671"),
            ("PCA orthogonal", "11.2521", "20.2356", "0.9637", "1.8689"),
            ("PCA orthogonal local", "11.2521", "20.2374", "0.9637", "1.8683"),
            ("Fixed predicted field", "11.2521", "20.2326", "0.9656", "1.8671"),
            ("Blockwise operator", "11.2520", "24.3003", "0.9656", "1.8671"),
        ),
        widths=(1.85, 1.0, 1.1, 0.85, 0.85),
    )
    doc.add_paragraph(
        "PCA-DAPS changes image PSNR by only +0.0007 dB and SSIM by +0.0002. "
        "The paired reblur gain is +4.92 dB [4.29, 5.57], PSF L1 changes by -0.666 "
        "[-1.25, -0.15], and the centroid interval crosses zero. The blockwise result "
        "is favorable operator matching and is not presented as general superiority."
    )

    add_table(
        doc,
        ("Grid", "Runs", "Complex PSF L1", "Complex operator", "All PSF L1", "Peak MiB"),
        (
            ("4x4", "2", "1.41229", "0.03811", "1.30813", "306.6"),
            ("8x8", "2", "0.90935", "0.08944", "0.59533", "385.2"),
            ("16x16", "2", "1.29178", "0.16145", "1.21088", "564.9"),
        ),
        widths=(0.65, 0.55, 1.05, 1.1, 1.0, 0.8),
    )
    doc.add_paragraph(
        "The 8x8 grid is best in direct field recovery. The 4x4 result shows that a "
        "smoother operator can fit the response while missing individual PSFs. The "
        "16x16 result degrades under the same training budget. This is a grid-specific "
        "residual-head retraining, not a full retraining of every predictor component."
    )
    doc.add_page_break()
    add_table(
        doc,
        ("Mismatch evaluation", "PSF L1", "Operator error"),
        (
            ("Matched 8x8", "0.60786", "0.08516"),
            ("4x4 operator on 8x8 observation", "-", "16.84224"),
            ("16x16 operator on 8x8 observation", "-", "10.94374"),
            ("8x8 predictor on 4x4 observation", "1.34669", "0.03165"),
            ("8x8 predictor on 16x16 observation", "1.19360", "0.15785"),
            ("Discontinuous reference", "0.73689", "0.12159"),
        ),
        widths=(3.0, 0.9, 1.1),
    )
    doc.add_paragraph(
        "The discontinuous-field reference has boundary moment jump 7.054; the prediction "
        "has 0.191. The predictor therefore under-represents abrupt spatial changes. This "
        "is now stated in the abstract-level scope, Discussion, and Conclusion."
    )
    doc.add_page_break()

    add_heading(doc, "Point-by-point response", 1)
    grouped = defaultdict(list)
    for item in comments:
        grouped[str(item["reviewer"])].append(item)
    for reviewer in sorted(grouped, key=int):
        add_heading(doc, f"Reviewer {reviewer}", 1)
        for item in sorted(grouped[reviewer], key=lambda value: int(value["number"])):
            key = (reviewer, int(item["number"]))
            heading = doc.add_heading(
                f"Comment {reviewer}.{item['number']}", level=2
            )
            heading.paragraph_format.keep_with_next = True
            add_comment(doc, item["comment"])
            add_response(doc, R[key])

    add_heading(doc, "Remaining evidence boundaries", 1)
    doc.add_paragraph(
        "The revision distinguishes completed evidence from unresolved questions. The "
        "following remain outside the present claim and are stated in the manuscript."
    )
    for text in (
        "Full factorial decoupling, Jacobi/Gauss-Seidel, shared-versus-separate schedule, and ODE-solver ablations.",
        "The complete overlap/window matrix at 0/25/50/75 percent and linear/Hann/cosine windows.",
        "Five-seed uncertainty and posterior-diversity maps for every baseline.",
        "A multi-source independent cohort and paired real or semi-real data with calibrated PSFs.",
        "512x512 and megapixel runtime, memory, and scalability.",
    ):
        add_bullet(doc, text)

    doc.save(OUTPUT)


if __name__ == "__main__":
    build()
