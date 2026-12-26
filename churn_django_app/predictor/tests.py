from django.test import SimpleTestCase

from . import ml


class ChurnAppTests(SimpleTestCase):
    def test_gender_excluded_from_schema(self):
        names = [f["name"] for f in ml.get_schema()["features"]]
        self.assertNotIn("Gender", names)
        self.assertIn("Senior Citizen", names)
        self.assertEqual(len(names), 18)

    def test_high_and_low_risk_profiles(self):
        high = ml.predict({"Tenure Months": 1, "Monthly Charges": 95, "Total Charges": 95,
                           "Contract": "Month-to-month", "Internet Service": "Fiber optic",
                           "Online Security": "No", "Tech Support": "No"})
        low = ml.predict({"Tenure Months": 70, "Monthly Charges": 25, "Total Charges": 1750,
                          "Contract": "Two year", "Internet Service": "No"})
        self.assertGreater(high["proba"], low["proba"])
        self.assertTrue(high["flagged"])
        self.assertFalse(low["flagged"])
        self.assertEqual(len(high["drivers"]), 8)

    def test_drivers_are_original_features(self):
        out = ml.predict({})
        names = {f["name"] for f in ml.get_schema()["features"]}
        self.assertTrue(all(d["feature"] in names for d in out["drivers"]))

    def test_invalid_input_falls_back_to_defaults(self):
        out = ml.predict({"Tenure Months": "abc", "Contract": "nonsense"})
        self.assertTrue(0.0 <= out["proba"] <= 1.0)

    def test_view_get_and_post(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertNotContains(r, 'name="Gender"')
        r = self.client.post("/", {"Tenure Months": "1", "Contract": "Month-to-month"})
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "churn risk")
