"""Compare a student with the 'Ready' benchmark and rank the gaps."""
from .config import ACTIONABLE, CLASSES, FEATURES, LOWER_IS_BETTER
from .preprocessing import validate_student

ADVICE = {
    "cgpa": "Focus on upcoming semester exams; CGPA is used in company cut-offs.",
    "active_backlogs": "Clear backlogs first; many companies reject active backlogs.",
    "programming": "Code daily in one language and solve practice problems.",
    "dsa": "Study arrays, strings, linked lists, trees and graphs; solve 3-5 problems a week.",
    "database_sql": "Practise joins, grouping, subqueries and normalisation.",
    "core_subjects": "Revise OOP, DBMS, operating systems and computer networks.",
    "certifications": "Complete a certification related to your target role.",
    "projects": "Build one complete project and publish it on GitHub.",
    "internships": "Apply for internships, virtual programmes or open-source work.",
    "aptitude_score": "Practise quantitative, logical and verbal questions with timed tests.",
    "communication": "Practise group discussions and speaking about your projects.",
    "mock_interviews": "Schedule mock interviews and note the feedback.",
    "prep_hours_week": "Set a fixed weekly study timetable.",
}


def ready_probability(model, frame) -> float:
    return float(model.predict_proba(frame)[0][CLASSES.index("Ready")])


def analyse(student: dict, bundle: dict) -> dict:
    """Return the prediction and a prioritised list of skill gaps.

    'impact' is how much the model's 'Ready' probability changes if only that
    attribute is raised to the benchmark. It describes the model's behaviour
    and is not a guarantee of a real placement outcome.
    """
    model, benchmarks = bundle["model"], bundle["benchmarks"]
    frame = validate_student(student)
    probabilities = model.predict_proba(frame)[0]
    current_ready = ready_probability(model, frame)

    gaps = []
    for name in ACTIONABLE:
        value, target = student[name], benchmarks[name]
        if name in LOWER_IS_BETTER:
            gap = value - target
        else:
            gap = target - value
        if gap <= 0:
            continue

        improved = frame.astype(float)
        improved.loc[0, name] = target
        _, low, high, _, _ = FEATURES[name]
        gaps.append({
            "feature": name,
            "skill": FEATURES[name][0],
            "current": value,
            "target": round(float(target), 2),
            "gap_pct": round(100 * gap / (high - low), 1),
            "impact": round(ready_probability(model, improved) - current_ready, 4),
            "advice": ADVICE[name],
        })

    # Biggest model impact first; size of the gap breaks ties.
    gaps.sort(key=lambda g: (g["impact"], g["gap_pct"]), reverse=True)

    return {
        "prediction": CLASSES[int(probabilities.argmax())],
        "probabilities": {c: float(p) for c, p in zip(CLASSES, probabilities)},
        "gaps": gaps,
    }
