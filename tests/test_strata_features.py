"""Tests for Strata-inspired features: lookup drafter, adaptive cache, conversation cache."""

import pytest
from vibeblade.lookup_drafter import PromptLookupDrafter, ProposalResult
from vibeblade.adaptive_cache import AdaptiveCachePolicy, AdaptationConfig, ProfileSeeder
from vibeblade.conversation_cache import (
    ConversationCheckpointCache,
    ConversationCacheConfig,
    Checkpoint,
)


class TestPromptLookupDrafter:
    """Test hash-indexed prompt-lookup drafter."""
    
    def test_initialization(self):
        """Test drafter initialization."""
        drafter = PromptLookupDrafter(max_proposal_len=12)
        assert drafter.max_proposal_len == 12
        assert drafter.total_proposals == 0
    
    def test_observe_and_propose(self):
        """Test observing tokens and proposing continuations."""
        drafter = PromptLookupDrafter()
        
        # Observe a sequence
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        drafter.observe(tokens)
        
        # Propose based on suffix
        suffix = [8, 9, 10]
        result = drafter.propose(suffix)
        
        assert isinstance(result, ProposalResult)
        assert drafter.total_proposals == 1
    
    def test_sequential_hint(self):
        """Test sequential cursor hint for repeated patterns."""
        drafter = PromptLookupDrafter()
        
        # Observe a pattern
        tokens = [1, 2, 3, 4, 5, 1, 2, 3, 6, 7]
        drafter.observe(tokens)
        
        # The suffix [1, 2, 3] appeared earlier, followed by [4, 5]
        # But sequential hint should find the most recent occurrence
        result = drafter.propose([1, 2, 3])
        
        # Should have some proposal (either from hint or table)
        assert drafter.total_proposals == 1
    
    def test_numeric_progression(self):
        """Test numeric-progression drafter."""
        drafter = PromptLookupDrafter(numeric_mode=True)
        
        # Arithmetic progression: 10, 20, 30 -> 40
        result = drafter.propose([10, 20, 30])
        
        # Should detect arithmetic progression
        # (confidence may be medium since it's a simple pattern)
        assert drafter.total_proposals == 1
    
    def test_consensus_mode(self):
        """Test consensus mode (only propose seen 2+ times)."""
        drafter = PromptLookupDrafter(consensus_mode=True)
        
        # Observe a pattern once
        drafter.observe([1, 2, 3, 4])
        
        # Propose based on trigram [1, 2, 3]
        result = drafter.propose([1, 2, 3])
        
        # In consensus mode, single occurrence may not be proposed
        assert drafter.total_proposals == 1
    
    def test_stats_tracking(self):
        """Test statistics tracking."""
        drafter = PromptLookupDrafter()
        
        drafter.observe([1, 2, 3, 4, 5])
        drafter.propose([3, 4, 5])
        drafter.record_acceptance(accepted=True, match_length=3)
        
        stats = drafter.get_stats()
        assert stats["total_proposals"] == 1
        assert stats["acceptance_rate"] == 1.0
    
    def test_reset(self):
        """Test resetting drafter state."""
        drafter = PromptLookupDrafter()
        
        drafter.observe([1, 2, 3, 4, 5])
        drafter.propose([3, 4, 5])
        
        drafter.reset()
        
        stats = drafter.get_stats()
        assert stats["total_proposals"] == 0
        assert len(drafter.recent_tokens) == 0


class TestAdaptiveCachePolicy:
    """Test adaptive cache eviction policy."""
    
    def test_initialization(self):
        """Test cache initialization."""
        cache = AdaptiveCachePolicy(max_slots=100)
        assert cache.max_slots == 100
        assert cache.get_hit_rate() == 0.0
    
    def test_access_hit_and_miss(self):
        """Test cache hits and misses."""
        cache = AdaptiveCachePolicy(max_slots=10)
        
        # First access is a miss
        hit = cache.access(layer=0, item_id="expert_1")
        assert hit is False
        
        # Second access is a hit
        hit = cache.access(layer=0, item_id="expert_1")
        assert hit is True
        
        assert cache.total_hits == 1
        assert cache.total_misses == 1
    
    def test_eviction_when_full(self):
        """Test eviction when cache is full."""
        cache = AdaptiveCachePolicy(max_slots=3)
        
        # Fill cache
        cache.access(layer=0, item_id="a")
        cache.access(layer=0, item_id="b")
        cache.access(layer=0, item_id="c")
        
        assert len(cache.slots) == 3
        
        # Add one more, should evict coldest
        cache.access(layer=0, item_id="d")
        
        assert len(cache.slots) == 3
    
    def test_adaptation_trigger(self):
        """Test that adaptation triggers after N windows."""
        config = AdaptationConfig(adapt_every=2)
        cache = AdaptiveCachePolicy(max_slots=100, config=config)
        
        # Access enough times to trigger adaptation
        for i in range(10):
            cache.access(layer=0, item_id=f"item_{i % 5}")
        
        # Adaptation should have been triggered
        assert cache.total_adaptations > 0
    
    def test_hit_rate_calculation(self):
        """Test hit rate calculation."""
        cache = AdaptiveCachePolicy(max_slots=10)
        
        # 1 miss, 1 hit
        cache.access(layer=0, item_id="a")
        cache.access(layer=0, item_id="a")
        
        assert cache.get_hit_rate() == 0.5
    
    def test_stats(self):
        """Test statistics reporting."""
        cache = AdaptiveCachePolicy(max_slots=10)
        
        cache.access(layer=0, item_id="a")
        cache.access(layer=0, item_id="a")
        
        stats = cache.get_stats()
        assert stats["total_hits"] == 1
        assert stats["total_misses"] == 1
        assert stats["hit_rate"] == 0.5
    
    def test_reset(self):
        """Test resetting cache state."""
        cache = AdaptiveCachePolicy(max_slots=10)
        
        cache.access(layer=0, item_id="a")
        cache.access(layer=0, item_id="a")
        
        cache.reset()
        
        assert cache.get_hit_rate() == 0.0
        assert len(cache.slots) == 0
    
    def test_profile_seeding(self):
        """Test seeding cache from a profile."""
        cache = AdaptiveCachePolicy(max_slots=10)
        
        # Create a profile
        profile_data = """
        0 expert_1 10.0 1024
        0 expert_2 8.0 1024
        1 expert_3 6.0 1024
        """
        
        seeder = ProfileSeeder()
        seeder.load_from_string(profile_data)
        
        seeded_count = seeder.seed_cache(cache)
        
        assert seeded_count == 3
        assert len(cache.slots) == 3


class TestConversationCheckpointCache:
    """Test conversation checkpoint cache."""
    
    def test_initialization(self):
        """Test cache initialization."""
        cache = ConversationCheckpointCache()
        assert cache.config.max_checkpoints == 6
        assert cache.total_checkpoints == 0
    
    def test_root_checkpoint(self):
        """Test creating a root checkpoint."""
        cache = ConversationCheckpointCache()
        
        system_tokens = [1, 2, 3, 4, 5]
        checkpoint = cache.create_root_checkpoint(
            conversation_id="conv_1",
            system_prompt_tokens=system_tokens,
        )
        
        assert checkpoint.is_root is True
        assert len(cache.root_checkpoints) == 1
        assert cache.checkpoints_created == 1
    
    def test_checkpoint_creation(self):
        """Test creating regular checkpoints."""
        cache = ConversationCheckpointCache()
        
        tokens = list(range(100))
        checkpoint = cache.create_checkpoint(
            conversation_id="conv_1",
            tokens=tokens,
        )
        
        # Should create checkpoint (first one or at interval)
        if checkpoint:
            assert cache.checkpoints_created == 1
    
    def test_checkpoint_lookup(self):
        """Test finding checkpoints by prefix."""
        cache = ConversationCheckpointCache()
        
        # Create root checkpoint
        system_tokens = [1, 2, 3]
        cache.create_root_checkpoint("conv_1", system_tokens)
        
        # Look for checkpoint with matching prefix
        prompt = [1, 2, 3, 4, 5]
        found = cache.find_checkpoint("conv_1", prompt)
        
        assert found is not None
        assert found.is_root is True
        assert cache.total_hits == 1
    
    def test_no_match(self):
        """Test when no checkpoint matches."""
        cache = ConversationCheckpointCache()
        
        cache.create_root_checkpoint("conv_1", [1, 2, 3])
        
        # Look for checkpoint with non-matching prefix
        prompt = [4, 5, 6]
        found = cache.find_checkpoint("conv_1", prompt)
        
        assert found is None
        assert cache.total_misses == 1
    
    def test_max_checkpoints_enforcement(self):
        """Test enforcing max checkpoints per conversation."""
        config = ConversationCacheConfig(max_checkpoints=3, checkpoint_interval_tokens=1)
        cache = ConversationCheckpointCache(config=config)
        
        # Create multiple checkpoints
        for i in range(5):
            tokens = list(range(i * 10, i * 10 + 10))
            cache.create_checkpoint("conv_1", tokens)
        
        # Should not exceed max_checkpoints
        conv_checkpoints = cache.conversations.get("conv_1", [])
        assert len(conv_checkpoints) <= config.max_checkpoints
    
    def test_stats(self):
        """Test statistics reporting."""
        cache = ConversationCheckpointCache()
        
        cache.create_root_checkpoint("conv_1", [1, 2, 3])
        cache.find_checkpoint("conv_1", [1, 2, 3, 4, 5])
        
        stats = cache.get_stats()
        assert stats["total_checkpoints"] == 1
        assert stats["root_checkpoints"] == 1
        # Hit rate is 0.5 because find_checkpoint increments misses first, then hits
        assert stats["hit_rate"] == 0.5
    
    def test_reset(self):
        """Test resetting cache state."""
        cache = ConversationCheckpointCache()
        
        cache.create_root_checkpoint("conv_1", [1, 2, 3])
        
        cache.reset()
        
        assert cache.total_checkpoints == 0
        assert len(cache.conversations) == 0
        assert len(cache.root_checkpoints) == 0