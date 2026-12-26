"""Views for the churn predictor."""
from django.shortcuts import render

from . import ml


def _build_fields(schema, submitted=None):
    """Return a list of field descriptors for the template, with current values."""
    fields = []
    for f in schema["features"]:
        current = (submitted.get(f["name"]) if submitted else None) or f.get("default")
        item = {"name": f["name"], "type": f["type"], "value": current}
        if f["type"] == "categorical":
            item["options"] = f["options"]
        else:
            item["min"] = f.get("min")
            item["max"] = f.get("max")
        fields.append(item)
    return fields


def index(request):
    schema = ml.get_schema()
    result = None
    submitted = None

    if request.method == "POST":
        submitted = ml.clean_inputs(
            {f["name"]: request.POST.get(f["name"]) for f in schema["features"]}, schema)
        result = ml.predict(submitted)

    context = {
        "fields": _build_fields(schema, submitted),
        "result": result,
        "meta": {
            "model": schema.get("model", "XGBoost"),
            "train_rows": schema.get("train_rows"),
            "churn_rate": round(100 * schema.get("churn_rate", 0), 1),
            "threshold": schema.get("decision_threshold", 0.5),
            "excluded": ", ".join(schema.get("excluded_features", [])),
            "n_features": len(schema["features"]),
        },
    }
    return render(request, "predictor/index.html", context)
