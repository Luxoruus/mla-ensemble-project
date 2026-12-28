"""All services, and `assess(patient)`: the single entry point for the web app.

    from src.diseases.registry import assess
    assess({"age": 54, "sex": "male", ...})
"""

from collections.abc import Iterable, Mapping

from src.diseases.adapters import KidneyAdapter, ModelAdapter, PendingModelAdapter
from src.diseases.intake import parse_patient

SERVICES = {a.service_id: a for a in [
    KidneyAdapter("ckd", "kidney"),
    KidneyAdapter("kidney_stone", "kidney",
                  note="Low confidence: trained on only 90 urine samples."),
    ModelAdapter("liver_ilpd", "liver", "liver_web_schema.json",
                 labels=("Liver disease unlikely", "Liver disease likely")),
    ModelAdapter("liver_bupa", "liver", "liver_web_schema.json",
                 labels=("Liver disorder unlikely", "Liver disorder likely"),
                 note="Low confidence: the BUPA target is the dataset's 'selector' column, which "
                      "UCI reports as widely misread; it is not a confirmed diagnosis."),
    ModelAdapter("liver_covid", "liver", "liver_web_schema.json", kind="subtype",
                 labels=("Intrahepatic cholangiocarcinoma (ICC)", "Hepatocellular carcinoma (HCC)"),
                 note="Tumour subtype for a patient already diagnosed with liver cancer; "
                      "not a screening result. The probability is that of HCC."),
    ModelAdapter("heart", "heart", "heart_web_schema.json",
                 labels=("Heart disease unlikely", "Heart disease likely")),
    ModelAdapter("skin_lesion", "skin", "skin_web_schema.json",
                 labels=("Lower-risk lesion", "Lesion worth a dermatologist's review"),
                 note="Low confidence: precision is 0.30, so most flagged lesions are benign."),
    ModelAdapter("skin_dermatology", "skin", "skin_web_schema.json", kind="subtype",
                 note="Differential between six erythemato-squamous diseases; it always picks one "
                      "of the six and is not a skin-cancer screen."),
    PendingModelAdapter("diabetes", "diabetes", "diabetes_web_schema.json",
                        labels=("Diabetes unlikely", "Diabetes likely")),
]}

# The tumour-subtype service runs only when asked for.
OPT_IN = ("liver_covid",)
DEFAULT_SERVICES = tuple(s for s in SERVICES if s not in OPT_IN)


def warm_up():
    """Load every model once; call at application start-up."""
    for adapter in SERVICES.values():
        adapter.load()


def assess(patient: Mapping, selected: Iterable = None, explain: bool = True) -> list:
    """One Result per service in `selected` (default: all but the opt-in ones).

    Raises ValueError for impossible values, unknown fields or unknown services.
    """
    chosen = DEFAULT_SERVICES if selected is None else tuple(dict.fromkeys(selected))
    unknown = [s for s in chosen if s not in SERVICES]
    if unknown:
        raise ValueError(f"Unknown services: {unknown}")
    values = parse_patient(patient)
    return [SERVICES[s].run(values, explain) for s in chosen]
