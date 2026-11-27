import unittest

from predbatch.cache import KVCache, prefix_keys


class CacheTests(unittest.TestCase):
    def test_prefix_keys_include_parent_history(self):
        self.assertNotEqual(prefix_keys((1, 2, 3, 4), 2)[1], prefix_keys((9, 8, 3, 4), 2)[1])

    def test_shared_live_blocks_and_reference_counts(self):
        keys = prefix_keys((1, 2, 3, 4), 2)
        cache = KVCache(3, 2, True)
        self.assertEqual(cache.attach("a", keys, 3), 0)
        self.assertTrue(cache.reserve("a", 4))
        cache.publish("a", keys, 4)
        self.assertEqual(cache.attach("b", keys, 3), 2)
        self.assertEqual(cache.active_blocks, 2)
        cache.release("a")
        self.assertEqual(cache.active_blocks, 1)
        cache.check_invariants()
        cache.release("b")
        cache.check_invariants()
        self.assertEqual(cache.active_blocks, 0)

    def test_partial_blocks_are_private_and_active_blocks_cannot_be_evicted(self):
        keys = prefix_keys((1, 2, 3, 4), 2)
        cache = KVCache(1, 2, True)
        cache.attach("a", keys, 0)
        self.assertTrue(cache.reserve("a", 1))
        cache.publish("a", keys, 1)
        self.assertEqual(cache.attach("b", keys, 2), 0)
        self.assertFalse(cache.reserve("b", 1))
        cache.release("a")
        self.assertTrue(cache.reserve("b", 1))
        cache.check_invariants()

    def test_lru_and_atomic_failed_reservation(self):
        cache = KVCache(2, 2, True)
        a = prefix_keys((1, 2), 2)
        b = prefix_keys((3, 4), 2)
        for owner, keys in (("a", a), ("b", b)):
            cache.attach(owner, keys, 0)
            self.assertTrue(cache.reserve(owner, 2))
            cache.publish(owner, keys, 2)
            cache.release(owner)
        self.assertEqual(cache.attach("touch-a", a, 2), 2)
        cache.release("touch-a")
        cache.attach("c", [], 0)
        self.assertFalse(cache.reserve("c", 6))
        self.assertEqual(len(cache.owners["c"]), 0)
        self.assertTrue(cache.reserve("c", 2))
        self.assertNotIn(b[0], cache.index)
        self.assertIn(a[0], cache.index)
        cache.check_invariants()
