"""Run with python -m unittest discover -s tests -p test_checkpoint_routing.py."""
import tempfile
import unittest
from pathlib import Path
from demo.checkpoints import CheckpointRouter

class CheckpointRoutingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('cub200', 'flowers102'):
            (self.root/name).mkdir()
            (self.root/name/'best.pt').touch()

    def test_switch_back_restores_correct_weights(self):
        router = CheckpointRouter(self.root)
        loaded = []
        for name in ('cub200', 'cub200', 'flowers102', 'cub200'):
            router.activate(name, lambda path: loaded.append(path.parent.name))
        self.assertEqual(loaded, ['cub200', 'flowers102', 'cub200'])

    def test_missing_weights_never_fall_back(self):
        (self.root/'cub200/best.pt').unlink()
        with self.assertRaises(FileNotFoundError):
            CheckpointRouter(self.root).activate('cub200', lambda _: self.fail('Must not load'))

    def test_load_failure_invalidates_active_model(self):
        router = CheckpointRouter(self.root)
        router.activate('cub200', lambda _: None)
        def fail(_):
            raise RuntimeError('incompatible weights')
        with self.assertRaises(RuntimeError):
            router.activate('flowers102', fail)
        self.assertIsNone(router.active)
        loaded = []
        router.activate('cub200', loaded.append)
        self.assertEqual(len(loaded), 1)

    def test_zero_shot_requires_explicit_selection(self):
        with self.assertRaises(ValueError):
            CheckpointRouter()
        router = CheckpointRouter(zero_shot=True)
        router.activate('cub200', lambda _: self.fail('Should not load weights'))
        with self.assertRaises(ValueError):
            router.activate('../other', lambda _: None)

if __name__ == '__main__':
    unittest.main()
