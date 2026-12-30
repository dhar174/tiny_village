import unittest
from unittest.mock import MagicMock

from actions import Action, ActionTemplate, Condition
from tests.social_action_test_utils import build_character


class TestActionExecution(unittest.TestCase):
    def setUp(self):
        self.graph_manager = MagicMock()
        self.alice = build_character("Alice")
        self.bob = build_character("Bob", status="idle")

    def test_action_execute_applies_effects_and_updates_graph(self):
        action = Action(
            name="BoostAndSetStatus",
            preconditions=[],
            effects=[
                {"targets": ["initiator"], "attribute": "energy", "change_value": -2},
                {"targets": ["target"], "attribute": "status", "change_value": "set:active"},
            ],
            initiator=self.alice,
            target=self.bob,
            graph_manager=self.graph_manager,
        )

        result = action.execute(character=self.alice)

        self.assertTrue(result)
        self.assertEqual(self.alice.energy, 98.0)  # native 0-100 default energy (#740)
        self.assertEqual(self.bob.status, "active")
        self.graph_manager.update_node_attribute.assert_any_call(
            self.alice.uuid,
            "energy",
            98.0,
        )
        self.graph_manager.update_node_attribute.assert_any_call(
            self.bob.uuid,
            "status",
            "active",
        )
        self.assertEqual(self.graph_manager.update_node_attribute.call_count, 2)

    def test_action_execute_honors_real_condition_preconditions(self):
        condition = Condition("HasEnergy", "energy", self.alice, 200, ">=")  # native scale: reject above max (#740)
        action = Action(
            name="RequiresEnergy",
            preconditions=[condition],
            effects=[
                {"targets": ["initiator"], "attribute": "energy", "change_value": -1},
            ],
            initiator=self.alice,
            graph_manager=self.graph_manager,
        )

        result = action.execute(character=self.alice)

        self.assertFalse(result)
        self.assertEqual(self.alice.energy, 100.0)  # native unchanged (#740)
        self.graph_manager.update_node_attribute.assert_not_called()

    def test_action_template_passes_graph_manager_into_instantiated_action(self):
        template = ActionTemplate(
            "TemplateAction",
            [],
            [{"targets": ["initiator"], "attribute": "energy", "change_value": -1}],
            cost=0.25,
        )

        action = template.instantiate(
            {
                "initiator": self.alice,
                "target": self.bob,
                "graph_manager": self.graph_manager,
            }
        )

        self.assertIsInstance(action, Action)
        self.assertIs(action.graph_manager, self.graph_manager)
        self.assertIs(action.initiator, self.alice)
        self.assertIs(action.target, self.bob)


if __name__ == "__main__":
    unittest.main()
