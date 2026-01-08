
import threading
import time

class Node:
    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None

class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.cache = {}
        self.head = Node(0, 0)
        self.tail = Node(0, 0)
        self.head.next = self.tail
        self.tail.prev = self.head
        self.lock = threading.Lock()

    def _add_node(self, node):
        node.prev = self.head
        node.next = self.head.next
        self.head.next.prev = node
        self.head.next = node

    def _remove_node(self, node):
        prev_node = node.prev
        next_node = node.next
        prev_node.next = next_node
        next_node.prev = prev_node

    def get(self, key: int) -> int:
        with self.lock:
            if key in self.cache:
                node = self.cache[key]
                self._remove_node(node)
                self._add_node(node)
                return node.value
            return -1

    def put(self, key: int, value: int) -> None:
        with self.lock:
            if key in self.cache:
                self._remove_node(self.cache[key])

            node = Node(key, value)
            self._add_node(node)
            self.cache[key] = node

            if len(self.cache) > self.capacity:
                tail = self.tail.prev
                self._remove_node(tail)
                del self.cache[tail.key]

import random

def simulate_cache_usage(cache, thread_id):
    """Simulates a thread aggressively reading and writing to the cache."""
    for i in range(100):
        # 70% chance to write, 30% chance to read
        if random.random() < 0.7:
            key = random.randint(1, 20)
            value = random.randint(100, 200)
            print(f"Thread {thread_id}: Putting key {key} with value {value}")
            cache.put(key, value)
        else:
            key = random.randint(1, 20)
            print(f"Thread {thread_id}: Getting key {key}")
            cache.get(key)

        # Add a small delay to simulate real-world usage
        time.sleep(random.uniform(0.01, 0.05))

if __name__ == "__main__":
    cache_capacity = 10
    lru_cache = LRUCache(cache_capacity)

    threads = []
    for i in range(5):
        thread = threading.Thread(target=simulate_cache_usage, args=(lru_cache, i))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    print("\nFinal cache contents:")
    # We can't directly iterate over the cache as it's not thread-safe to do so without a lock.
    # We will get the items from the cache for verification.
    for key in range(1, 21): # Check a range of possible keys
        value = lru_cache.get(key)
        if value != -1:
            print(f"Key: {key}, Value: {value}")

    # Verify that the cache size does not exceed its capacity
    assert len(lru_cache.cache) <= cache_capacity, "Cache size exceeds capacity!"
    print("\nAssertion passed: Cache size is within capacity.")
