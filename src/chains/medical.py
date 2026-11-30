"""Task 2 LCEL Chain: High-Criticality Medical Automation."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.runnables import Runnable

from src.chains.base import ChainExecutionResult, execute_structured_task
from src.config import Settings
from src.prompts.task2_prompt import DEFAULT_TASK2_QUESTION, build_task2_prompt
from src.schemas import (
    DataPrivacyAnalysis,
    DoctorInTheLoopArchitecture,
    HallucinationAndBiasAnalysis,
    MedicalAutomationAnalysis,
    MedicalPoint,
    MedicalRisk,
)


def build_mock_medical_analysis(task_question: str) -> MedicalAutomationAnalysis:
    """Return a deterministic, schema-validated mock response for offline testing."""
    return MedicalAutomationAnalysis(
        task_question=task_question,
        criticality_level="high",
        can_safely_automate_autonomously=False,
        safe_role_summary=(
            "High-criticality medical tasks cannot safely be automated on their own. AI should "
            "only work as a clinician-supervised tool for triage flagging, note drafting, and "
            "cross-checking, leaving every diagnosis and treatment decision with a licensed doctor."
        ),
        executive_summary=(
            "Running AI autonomously in diagnosis, dosing, or emergency triage is unsafe because "
            "models can hallucinate facts, carry demographic bias, fail on new hospital data, and "
            "hold no clinical accountability. The only safe path is a Doctor-in-the-Loop setup "
            "with mandatory physician sign-off, deterministic emergency alerts, strict privacy "
            "controls, and formal clinical validation."
        ),
        advantages=[
            MedicalPoint(
                title="Faster Triage of Urgent Scans and Labs",
                explanation=(
                    "Assistive models can move suspected critical findings higher in a busy "
                    "worklist so clinicians review urgent patients sooner."
                ),
                clinical_context="Flagging a possible brain bleed on a head CT queue for immediate radiologist review.",
            ),
            MedicalPoint(
                title="Less Paperwork and Charting Time",
                explanation=(
                    "Medical scribing and summary tools draft visit notes and discharge letters, "
                    "giving doctors more time with patients after they review and edit the text."
                ),
                clinical_context="Preparing draft discharge summaries in the EHR for the attending physician to verify.",
            ),
            MedicalPoint(
                title="Extra Safety Net for Drug Interactions",
                explanation=(
                    "Decision-support alerts can cross-check new prescriptions against patient "
                    "allergies, lab values, and current medications."
                ),
                clinical_context="Warning a prescriber about a kidney-risky drug combination before the order is signed.",
            ),
            MedicalPoint(
                title="Second-Reader Support on Complex Data",
                explanation=(
                    "Imaging and waveform models highlight subtle patterns that might be missed "
                    "late in a long shift, acting as a second pair of eyes."
                ),
                clinical_context="Marking small lung nodules on screening scans for a radiologist to confirm.",
            ),
            MedicalPoint(
                title="Structured Pre-Visit Symptom Collection",
                explanation=(
                    "Guided intake forms organize patient history before the appointment and route "
                    "red-flag symptoms to clinical staff right away."
                ),
                clinical_context="Outpatient intake questionnaires that alert triage nurses when severe symptoms appear.",
            ),
        ],
        disadvantages=[
            MedicalPoint(
                title="Confident-Sounding Hallucinations",
                explanation=(
                    "Language models can invent lab numbers, allergies, or treatment steps that "
                    "sound completely plausible if nobody checks the source chart."
                ),
                clinical_context="An unverified AI summary listing the wrong medication dose or missing a drug allergy.",
            ),
            MedicalPoint(
                title="Demographic Bias and Unequal Accuracy",
                explanation=(
                    "Models trained on skewed hospital datasets often perform worse on "
                    "underrepresented age groups, sexes, or skin tones."
                ),
                clinical_context="Skin lesion or risk classifiers showing lower sensitivity for minority patient groups.",
            ),
            MedicalPoint(
                title="Silent Drops in Accuracy When Environments Change",
                explanation=(
                    "Switching imaging machines, lab assays, or hospital documentation habits can "
                    "degrade model calibration without obvious error messages."
                ),
                clinical_context="An early-warning sepsis model losing accuracy after an EHR workflow update.",
            ),
            MedicalPoint(
                title="Automation Bias and Alert Fatigue",
                explanation=(
                    "Busy clinicians may either trust a wrong AI suggestion too quickly or ignore "
                    "important warnings because of too many false alarms."
                ),
                clinical_context="Overloaded ICU staff clicking past repetitive alerts during peak hours.",
            ),
            MedicalPoint(
                title="No Legal or Ethical Accountability",
                explanation=(
                    "Software cannot hold a medical license, explain risks empathetically to a "
                    "family, or take responsibility when care goes wrong."
                ),
                clinical_context="Unclear liability if an unreviewed software recommendation delays urgent treatment.",
            ),
        ],
        medical_ai_risks=[
            MedicalRisk(
                risk_name="Missed Life-Threatening Condition",
                patient_safety_impact=(
                    "A false negative on stroke, sepsis, or heart attack symptoms can delay care "
                    "and lead to permanent harm or death."
                ),
                mitigation_control=(
                    "Never allow AI to rule out urgent conditions automatically; require clinician "
                    "assessment and hard vital-sign escalation rules."
                ),
            ),
            MedicalRisk(
                risk_name="Wrong Medication Dose or Contraindication",
                patient_safety_impact=(
                    "Errors in pediatric weight dosing or kidney-adjusted prescriptions can cause "
                    "immediate toxicity."
                ),
                mitigation_control=(
                    "Use deterministic pharmacy calculators and require pharmacist plus physician "
                    "verification before any order goes through."
                ),
            ),
            MedicalRisk(
                risk_name="Alert Fatigue in Clinical Workflows",
                patient_safety_impact=(
                    "Noisy false positives slow staff down and cause genuine emergencies to blend "
                    "into routine pop-ups."
                ),
                mitigation_control=(
                    "Tune thresholds in prospective hospital trials and track alert override rates "
                    "continuously."
                ),
            ),
            MedicalRisk(
                risk_name="Using Unvalidated Chatbots as Medical Tools",
                patient_safety_impact=(
                    "General-purpose LLMs lack medical device testing and can give unsafe triage "
                    "or treatment advice."
                ),
                mitigation_control=(
                    "Restrict clinical tools to regulated SaMD software with strict scope limits "
                    "and clear warnings."
                ),
            ),
        ],
        hallucination_and_bias=HallucinationAndBiasAnalysis(
            hallucination_risks=(
                "Generative models predict likely words rather than checking clinical truth, so "
                "they can fabricate citations, misread abbreviations, or fill in missing chart facts."
            ),
            algorithmic_bias_sources=(
                "Unequal healthcare access, missing demographic tags, and data pulled from only a "
                "few hospitals bake historical disparities into trained models."
            ),
            clinical_harm_potential=(
                "Biased risk scores can under-prioritize minority, female, or elderly patients for "
                "pain relief, specialist referrals, or ICU beds."
            ),
            mitigation_controls=[
                "Ground every model output directly in verified EHR records with clickable source links.",
                "Force the system to abstain ('insufficient data') when inputs are noisy or incomplete.",
                "Test accuracy separately across age, sex, and ethnic subgroups before rollout and every quarter after.",
            ],
        ),
        data_privacy=DataPrivacyAnalysis(
            sensitive_data_challenges=(
                "Patient notes, lab results, and scan headers contain Protected Health Information "
                "(PHI) that could be leaked, logged improperly, or retained by external model APIs."
            ),
            regulatory_frameworks=[
                "HIPAA Privacy and Security Rules (United States)",
                "GDPR Special Category Health Data rules (EU/UK)",
                "FDA Software as a Medical Device (SaMD) and Good Machine Learning Practice",
            ],
            technical_safeguards=[
                "Strip or tokenize patient identifiers before sending context to inference endpoints.",
                "Use TLS in transit, AES-256 encryption at rest, and strict role-based access control.",
                "Require zero-data-retention agreements (BAAs) and keep immutable access audit logs.",
            ],
        ),
        doctor_in_the_loop_architecture=DoctorInTheLoopArchitecture(
            architecture_overview=(
                "EHR data passes through a privacy filter and deterministic safety check before "
                "reaching an assistive model grounded in clinical guidelines. The output appears "
                "inside the clinician's chart as a draft suggestion with source evidence, and "
                "nothing is ordered or finalized without a doctor's signature."
            ),
            human_verification_gates=[
                "A licensed physician must review and sign every draft note, triage flag, or care recommendation.",
                "Pharmacists and deterministic dose-checkers verify all medication and allergy alerts.",
                "The UI displays exact EHR evidence and uncertainty notes so clinicians can check claims quickly.",
            ],
            emergency_escalation_protocol=(
                "Rule-based monitors for critical vitals, chest pain, breathing trouble, or self-harm "
                "keywords bypass AI summaries completely and trigger immediate escalation via pager "
                "and EHR red alerts to on-call emergency staff."
            ),
            clinical_validation_requirements=(
                "Multi-hospital retrospective testing, silent shadow-mode trials alongside real staff, "
                "prospective clinical studies, regulatory clearance where required, and ongoing "
                "post-deployment drift monitoring."
            ),
        ),
        final_conclusion=(
            "High-criticality medical tasks cannot safely be automated autonomously. AI is useful "
            "only as a carefully validated, privacy-safe assistant inside a Doctor-in-the-Loop "
            "workflow where human clinicians keep full authority and responsibility."
        ),
    )


def run_medical_chain(
    settings: Settings,
    *,
    user_context: Optional[str] = None,
    task_question: str = DEFAULT_TASK2_QUESTION,
    mock: bool = False,
    llm_override: Optional[Any] = None,
    chain_override: Optional[Runnable[dict[str, Any], Any]] = None,
) -> ChainExecutionResult[MedicalAutomationAnalysis]:
    """Execute Task 2 (Medical Automation) via LCEL or explicit mock mode."""
    return execute_structured_task(
        task_id=2,
        task_name="medical_automation",
        task_question=task_question,
        prompt=build_task2_prompt(),
        schema_cls=MedicalAutomationAnalysis,
        mock_factory=build_mock_medical_analysis,
        settings=settings,
        user_context=user_context,
        mock=mock,
        llm_override=llm_override,
        chain_override=chain_override,
    )
