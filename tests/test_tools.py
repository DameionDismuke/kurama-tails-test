import unittest

from kurama.tools import (
    find_shinobi,
    get_available_shinobi,
    build_squad
)


class TestShinobiTools(unittest.TestCase):

    def test_medical_specialist(self):
        result = find_shinobi("medical")

        self.assertEqual(result["count"], 1)

        self.assertEqual(
            result["shinobi"][0]["name"],
            "Sakura"
        )

    def test_stealth_specialist(self):
        result = find_shinobi("stealth")

        self.assertEqual(result["count"], 1)

        self.assertEqual(
            result["shinobi"][0]["name"], 
            "Sai"
        )

    def test_available_count(self):
        result = get_available_shinobi()

        self.assertEqual(result["count"], 5)

    def test_unavailable_shinobi_excluded(self):
        result = get_available_shinobi()

        names = [ninja["name"] for ninja in result["shinobi"]]

        self.assertNotIn("Kakashi", names)

    def test_missing_capability(self):
        result = find_shinobi("teleportation")

        self.assertEqual(result["count"], 0)

        self.assertEqual(
            result["shinobi"], []
        )

    def test_input_normalization(self):
        result = find_shinobi(" MEDICAL ")

        self.assertEqual(result["count"], 1)

        self.assertEqual(
            result["shinobi"][0]["name"], 
            "Sakura"
        )

    def test_medical_support_alias(self):
        result = find_shinobi("medical support")

        self.assertEqual(result["count"], 1)
        self.assertEqual(
            result["shinobi"][0]["name"],
            "Sakura"
    )

        
    def test_valid_squad(self):
        result = build_squad(
            ["medical support", "stealth", "strategy"],
            3
        )

        self.assertTrue(result["validation_passed"])
        self.assertEqual(result["actual_size"], 3)
        self.assertEqual(result["missing_skills"], [])

        names = {
            ninja["name"]
            for ninja in result["selected_squad"]
        }

        self.assertEqual(
            names,
            {"Sakura", "Sai", "Shikamaru"}
        )


    def test_squad_missing_capability(self):
        result = build_squad(
            ["medical", "teleportation"],
            3
        )

        self.assertFalse(result["validation_passed"])
        self.assertIn(
            "teleportation",
            result["missing_skills"]
        )

    def test_squad_exceeds_availability(self):
        result = build_squad(["medical"], 10)

        self.assertFalse(result["validation_passed"])
        self.assertEqual(result["actual_size"], 5)
    


if __name__ == "__main__":
    unittest.main()
