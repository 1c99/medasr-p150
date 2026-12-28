"""The development and gate dictations (docs/GATES.md section 2). Every text is invented for this port: no real
patient, no real record. dev/make_audio.py speaks them with macOS voices. DEV items are for any device setting;
GATE items are never run before the gate run."""

from __future__ import annotations

from typing import NamedTuple


class Item(NamedTuple):
    id: str
    voice: str  # a macOS `say` voice
    noisy: bool  # white noise at SNR_DB is added
    text: str


SNR_DB = 10.0

DEV_ITEMS = (
    Item("d01", "Samantha", False,
         "Chief complaint colon right knee pain period. A 34 year old runner reports swelling after a twisting "
         "injury last week period. There is no locking or instability period."),
    Item("d02", "Daniel", False,
         "Findings colon the thyroid gland is mildly enlarged period. A nodule in the left lobe measures 9 "
         "millimeters period. No suspicious cervical lymph nodes period."),
    Item("d03", "Karen", True,
         "Assessment and plan colon iron deficiency anemia period. Start ferrous sulfate 325 milligrams every other "
         "day and repeat the blood count in eight weeks period."),
    Item("d04", "Moira", False,
         "Past medical history includes asthma, gastroesophageal reflux, and migraine. Current medications are "
         "budesonide, omeprazole, and sumatriptan as needed."),
    Item("d05", "Rishi", True,
         "Operative note colon open inguinal hernia repair with mesh period. The ilioinguinal nerve was identified "
         "and preserved period. Counts were correct period."),
    Item("d06", "Samantha", False,
         "Exam type colon MRI lumbar spine without contrast period. Indication colon low back pain radiating to the "
         "left leg for three months period. Technique colon sagittal and axial T1 and T2 weighted images period. "
         "Findings colon vertebral body heights are preserved period. There is disc desiccation at L4 L5 and L5 S1 "
         "period. At L4 L5 there is a left paracentral disc protrusion that contacts the descending L5 nerve root "
         "period. The central canal is mildly narrowed period. The conus medullaris ends at L1 and has normal signal "
         "period. New paragraph. Impression colon left paracentral disc protrusion at L4 L5 with contact of the left "
         "L5 nerve root period. Mild degenerative disc disease at L5 S1 period."),
)

GATE_ITEMS = (
    Item("g01", "Samantha", False,
         "Exam type colon chest radiograph two views period. Findings colon the lungs are clear period. The cardiac "
         "silhouette is normal in size period. No pleural effusion or pneumothorax period."),
    Item("g02", "Daniel", False,
         "Chief complaint colon shortness of breath period. A 71 year old woman with heart failure reports orthopnea "
         "and ankle swelling for five days period."),
    Item("g03", "Karen", True,
         "Current medications are metformin 500 milligrams twice daily, amlodipine 5 milligrams daily, and "
         "rosuvastatin 10 milligrams at night. She has no known drug allergies."),
    Item("g04", "Moira", False,
         "Findings colon there is a 4 millimeter nonobstructing calculus in the lower pole of the right kidney period. "
         "No hydronephrosis period. The urinary bladder is unremarkable period."),
    Item("g05", "Rishi", False,
         "Assessment and plan colon type two diabetes with a hemoglobin A1c of 8.4 percent period. Increase "
         "semaglutide and arrange a retinal examination period."),
    Item("g06", "Samantha", True,
         "On examination the abdomen is soft with tenderness in the left lower quadrant. There is no rebound or "
         "guarding. Temperature is 38.1 degrees Celsius."),
    Item("g07", "Daniel", False,
         "Impression colon acute nondisplaced fracture of the distal radius period. No dislocation period. Recommend "
         "orthopedic follow up and repeat films in ten days period."),
    Item("g08", "Karen", False,
         "The patient denies headache, blurred vision, or focal weakness. Cranial nerves two through twelve are "
         "intact and gait is steady."),
    Item("g09", "Moira", True,
         "Procedure colon upper endoscopy period. The esophagus showed grade B erosive esophagitis period. Biopsies "
         "were taken from the gastric antrum to test for Helicobacter pylori period."),
    Item("g10", "Rishi", False,
         "Echocardiogram shows a left ventricular ejection fraction of 35 percent with global hypokinesis. There is "
         "moderate mitral regurgitation."),
    Item("g11", "Samantha", False,
         "Follow up visit for hypothyroidism. TSH is 6.2, so we will increase levothyroxine to 88 micrograms daily "
         "and recheck in six weeks."),
    Item("g12", "Daniel", True,
         "Discharge instructions colon keep the incision dry for 48 hours period. Take acetaminophen for pain period. "
         "Return for fever, spreading redness, or drainage period."),
    Item("g13", "Karen", False,
         "Exam type colon CT head without contrast period. Indication colon fall from standing height while taking "
         "warfarin period. Technique colon axial images were obtained from the skull base to the vertex period. "
         "Findings colon there is no acute intracranial hemorrhage period. No mass effect or midline shift period. "
         "Gray white matter differentiation is preserved period. There are mild chronic small vessel ischemic changes "
         "in the periventricular white matter period. The ventricles and sulci are prominent in keeping with age "
         "period. The paranasal sinuses and mastoid air cells are clear period. There is a small right parietal scalp "
         "hematoma without an underlying skull fracture period. New paragraph. Impression colon no acute intracranial "
         "abnormality period. Right parietal scalp hematoma period."),
    Item("g14", "Moira", True,
         "This is a 66 year old man with chronic obstructive pulmonary disease seen for a worsening cough. Over the "
         "past four days the sputum has become thicker and turned yellow, and he needs his rescue inhaler every three "
         "hours. He quit smoking last year after forty years. He has had two similar episodes since January, one of "
         "which needed a short hospital stay. On examination he speaks in full sentences. The respiratory rate is 22 "
         "and the oxygen saturation is 91 percent on room air. There are scattered expiratory wheezes at both lung "
         "bases. The chest radiograph shows hyperinflation without a focal consolidation. The plan is prednisone 40 "
         "milligrams for five days, doxycycline for seven days, scheduled nebulized ipratropium and albuterol, and a "
         "follow up call in 48 hours."),
    Item("g15", "Rishi", False,
         "Operative note colon laparoscopic appendectomy period. Preoperative diagnosis colon acute appendicitis "
         "period. Anesthesia colon general period. The abdomen was entered through an umbilical port and "
         "pneumoperitoneum was established period. The appendix was inflamed but not perforated period. The "
         "mesoappendix was divided with an energy device period. The base was secured with two endoscopic loops and "
         "divided period. The specimen was removed in a retrieval bag period. Hemostasis was confirmed period. "
         "Estimated blood loss was 10 milliliters period. The patient was taken to recovery in stable condition "
         "period."),
    Item("g16", "Samantha", False,
         "Today I saw a 7 year old child with three days of cough, runny nose, and low grade fever. She is drinking "
         "well and playing normally. There is no increased work of breathing. The oxygen saturation is 98 percent on "
         "room air. Both eardrums are pearly and mobile, the throat is mildly red, and the lungs are clear without "
         "wheeze or crackles. This looks like a viral upper respiratory infection. I advised fluids, saline drops, "
         "and acetaminophen for discomfort. Antibiotics are not indicated. Her mother should bring her back if the "
         "fever lasts more than five days, if breathing becomes fast or labored, or if she stops drinking."),
)
