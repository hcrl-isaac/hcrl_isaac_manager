"""GPU guard: which cards it holds and when it lets them go (no Ray, no GPU)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu_guard import Holds, external_cards


class ExternalCardsTest(unittest.TestCase):
    def test_desktop_session_is_not_busy(self) -> None:
        self.assertEqual(external_cards([607], ray_gpus=0, hold_mib=1024), 0)

    def test_outside_process_on_a_free_card_is_held(self) -> None:
        self.assertEqual(external_cards([20000], ray_gpus=0, hold_mib=1024), 1)

    def test_ray_job_on_the_card_is_not_held(self) -> None:
        self.assertEqual(external_cards([20000], ray_gpus=1, hold_mib=1024), 0)

    def test_fractional_ray_job_counts_as_a_whole_card(self) -> None:
        self.assertEqual(external_cards([20000, 20000], ray_gpus=0.5, hold_mib=1024), 1)

    def test_starting_ray_job_with_no_memory_yet(self) -> None:
        self.assertEqual(external_cards([600, 600], ray_gpus=1, hold_mib=1024), 0)


class HoldsTest(unittest.TestCase):
    def test_holds_at_once_and_releases_after_quiet_polls(self) -> None:
        holds = Holds(release_after=3)
        self.assertEqual([holds.step(w) for w in [1, 0, 0, 0, 0]], [1, 1, 1, 0, 0])

    def test_busy_poll_resets_the_quiet_count(self) -> None:
        holds = Holds(release_after=3)
        self.assertEqual([holds.step(w) for w in [1, 0, 0, 1, 0, 0, 0]], [1, 1, 1, 1, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
