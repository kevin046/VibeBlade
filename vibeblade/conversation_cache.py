"""Conversation checkpoint cache for cross-turn reuse.

Strata idea #11: longest-prefix checkpoints with a pinned root, parked
conversations, and cross-turn reuse.

Key mechanisms:
- RAM checkpoints (up to 6, ~118 MB each) at the start of each assistant turn
  and every 16K prompt tokens
- Root checkpoint after the system prompt kept for good
- Checkpoint used when the new prompt starts with exactly its tokens
- Whole conversations parked in a bounded host-RAM cache (default 40% of free
  RAM, at most 8192 MiB, 2560 MiB floor)
- --prompt-cache-spread thins checkpoints geometrically from the end

Measured gains (Strata):
- Alternating agent/sub-agent histories reuse prompts efficiently
- Disk session files bound to the model and settings
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class Checkpoint:
    """A conversation checkpoint at a specific token position."""
    checkpoint_id: str
    tokens: List[int]  # The token sequence up to this checkpoint
    kv_state: Optional[Dict[str, Any]] = None  # Serialized KV cache state
    created_at: float = field(default_factory=time.time)
    access_count: int = 1
    is_root: bool = False  # Root checkpoints (after system prompt) are pinned
    token_position: int = 0  # Position in the conversation


@dataclass
class ConversationCacheConfig:
    """Configuration for conversation checkpoint cache."""
    max_checkpoints: int = 6  # Max checkpoints per conversation
    checkpoint_interval_tokens: int = 16000  # Checkpoint every N tokens
    max_conversations: int = 8  # Max parked conversations
    max_memory_bytes: int = 8 * 1024 * 1024 * 1024  # 8 GiB max
    min_memory_bytes: int = 2560 * 1024 * 1024  # 2.5 GiB floor
    memory_fraction: float = 0.4  # Use 40% of free RAM
    spread_checkpoints: bool = False  # Thin checkpoints geometrically from end


class ConversationCheckpointCache:
    """Conversation checkpoint cache with cross-turn reuse.
    
    Maintains checkpoints at the start of each assistant turn and every
    16K prompt tokens. Enables fast resumption of alternating conversations
    (e.g., agent/sub-agent patterns).
    """
    
    def __init__(self, config: Optional[ConversationCacheConfig] = None):
        """Initialize conversation checkpoint cache.
        
        Args:
            config: Cache configuration (uses defaults if None)
        """
        self.config = config or ConversationCacheConfig()
        
        # Conversation registry: conversation_id -> list of checkpoints
        self.conversations: Dict[str, List[Checkpoint]] = {}
        
        # Root checkpoints (pinned, never evicted)
        self.root_checkpoints: Dict[str, Checkpoint] = {}
        
        # Memory tracking
        self.total_memory_bytes = 0
        
        # Statistics
        self.total_checkpoints = 0
        self.total_hits = 0
        self.total_misses = 0
        self.checkpoints_created = 0
        self.checkpoints_evicted = 0
    
    def _conversation_key(self, model_id: str, settings_hash: str) -> str:
        """Generate a unique key for a conversation (bound to model + settings)."""
        return f"{model_id}:{settings_hash}"
    
    def _checkpoint_id(self, tokens: List[int]) -> str:
        """Generate a checkpoint ID from token sequence."""
        # Hash the token sequence for a unique ID
        token_bytes = bytes(str(tokens), 'utf-8')
        return hashlib.sha256(token_bytes).hexdigest()[:16]
    
    def create_root_checkpoint(
        self,
        conversation_id: str,
        system_prompt_tokens: List[int],
        kv_state: Optional[Dict[str, Any]] = None,
    ) -> Checkpoint:
        """Create a root checkpoint after the system prompt.
        
        Root checkpoints are pinned and never evicted.
        
        Args:
            conversation_id: Unique conversation identifier
            system_prompt_tokens: Token IDs of the system prompt
            kv_state: Optional serialized KV cache state
        
        Returns:
            The created root checkpoint
        """
        checkpoint_id = self._checkpoint_id(system_prompt_tokens)
        
        checkpoint = Checkpoint(
            checkpoint_id=checkpoint_id,
            tokens=system_prompt_tokens.copy(),
            kv_state=kv_state,
            is_root=True,
            token_position=len(system_prompt_tokens),
        )
        
        # Store as root checkpoint
        self.root_checkpoints[checkpoint_id] = checkpoint
        
        # Also add to conversation
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        self.conversations[conversation_id].append(checkpoint)
        
        self.total_checkpoints += 1
        self.checkpoints_created += 1
        
        return checkpoint
    
    def create_checkpoint(
        self,
        conversation_id: str,
        tokens: List[int],
        kv_state: Optional[Dict[str, Any]] = None,
    ) -> Optional[Checkpoint]:
        """Create a checkpoint at the current token position.
        
        Args:
            conversation_id: Unique conversation identifier
            tokens: Full token sequence so far
            kv_state: Optional serialized KV cache state
        
        Returns:
            The created checkpoint, or None if cache is full
        """
        # Check if we should create a checkpoint
        # (at start of assistant turn or every N tokens)
        if len(tokens) % self.config.checkpoint_interval_tokens != 0:
            # Only create at intervals unless it's the first checkpoint
            if conversation_id in self.conversations and self.conversations[conversation_id]:
                return None
        
        checkpoint_id = self._checkpoint_id(tokens)
        
        # Check if checkpoint already exists
        for existing in self.conversations.get(conversation_id, []):
            if existing.checkpoint_id == checkpoint_id:
                existing.access_count += 1
                self.total_hits += 1
                return existing
        
        # Create new checkpoint
        checkpoint = Checkpoint(
            checkpoint_id=checkpoint_id,
            tokens=tokens.copy(),
            kv_state=kv_state,
            token_position=len(tokens),
        )
        
        # Add to conversation
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        
        conv_checkpoints = self.conversations[conversation_id]
        
        # Check if we've hit the max checkpoints
        if len(conv_checkpoints) >= self.config.max_checkpoints:
            # Evict oldest non-root checkpoint
            self._evict_oldest_checkpoint(conversation_id)
        
        conv_checkpoints.append(checkpoint)
        
        # Track memory
        estimated_size = len(tokens) * 4  # Rough estimate: 4 bytes per token
        self.total_memory_bytes += estimated_size
        
        # Check memory budget
        if self.total_memory_bytes > self.config.max_memory_bytes:
            self._enforce_memory_budget()
        
        self.total_checkpoints += 1
        self.checkpoints_created += 1
        
        return checkpoint
    
    def find_checkpoint(
        self,
        conversation_id: str,
        prompt_tokens: List[int],
    ) -> Optional[Checkpoint]:
        """Find the longest-prefix checkpoint matching the prompt.
        
        Args:
            conversation_id: Unique conversation identifier
            prompt_tokens: Token IDs of the new prompt
        
        Returns:
            The matching checkpoint, or None if no match
        """
        self.total_misses += 1
        
        # Check root checkpoints first
        for root_id, root_checkpoint in self.root_checkpoints.items():
            if prompt_tokens[:len(root_checkpoint.tokens)] == root_checkpoint.tokens:
                self.total_hits += 1
                return root_checkpoint
        
        # Check conversation checkpoints (longest prefix match)
        if conversation_id not in self.conversations:
            return None
        
        conv_checkpoints = self.conversations[conversation_id]
        
        # Find the longest prefix match
        best_match: Optional[Checkpoint] = None
        best_match_len = 0
        
        for checkpoint in conv_checkpoints:
            checkpoint_len = len(checkpoint.tokens)
            if checkpoint_len > best_match_len:
                if prompt_tokens[:checkpoint_len] == checkpoint.tokens:
                    best_match = checkpoint
                    best_match_len = checkpoint_len
        
        if best_match:
            best_match.access_count += 1
            self.total_hits += 1
            return best_match
        
        return None
    
    def _evict_oldest_checkpoint(self, conversation_id: str) -> None:
        """Evict the oldest non-root checkpoint from a conversation."""
        if conversation_id not in self.conversations:
            return
        
        conv_checkpoints = self.conversations[conversation_id]
        
        # Find oldest non-root checkpoint
        oldest_idx = -1
        oldest_time = float('inf')
        
        for i, checkpoint in enumerate(conv_checkpoints):
            if not checkpoint.is_root and checkpoint.created_at < oldest_time:
                oldest_time = checkpoint.created_at
                oldest_idx = i
        
        if oldest_idx >= 0:
            evicted = conv_checkpoints.pop(oldest_idx)
            estimated_size = len(evicted.tokens) * 4
            self.total_memory_bytes -= estimated_size
            self.checkpoints_evicted += 1
    
    def _enforce_memory_budget(self) -> None:
        """Enforce memory budget by evicting old checkpoints."""
        while self.total_memory_bytes > self.config.max_memory_bytes:
            # Find oldest checkpoint across all conversations
            oldest_checkpoint: Optional[Checkpoint] = None
            oldest_conv_id: Optional[str] = None
            
            for conv_id, checkpoints in self.conversations.items():
                for checkpoint in checkpoints:
                    if not checkpoint.is_root:
                        if oldest_checkpoint is None or checkpoint.created_at < oldest_checkpoint.created_at:
                            oldest_checkpoint = checkpoint
                            oldest_conv_id = conv_id
            
            if oldest_checkpoint and oldest_conv_id:
                self._evict_oldest_checkpoint(oldest_conv_id)
            else:
                # No more checkpoints to evict
                break
    
    def spread_checkpoints(self, conversation_id: str) -> None:
        """Thin checkpoints geometrically from the end.
        
        Strata's --prompt-cache-spread: keeps more checkpoints at the start
        (where they're more likely to be reused) and fewer at the end.
        """
        if not self.config.spread_checkpoints:
            return
        
        if conversation_id not in self.conversations:
            return
        
        conv_checkpoints = self.conversations[conversation_id]
        
        if len(conv_checkpoints) <= 2:
            return
        
        # Keep first 2, then thin geometrically
        # Example: 6 checkpoints -> keep [0, 1, 3, 5] (skip 2, 4)
        keep_indices = {0, 1}
        step = 2
        idx = 3
        while idx < len(conv_checkpoints):
            keep_indices.add(idx)
            idx += step
        
        # Evict checkpoints not in keep_indices
        to_keep = [conv_checkpoints[i] for i in sorted(keep_indices) if i < len(conv_checkpoints)]
        
        for checkpoint in conv_checkpoints:
            if checkpoint not in to_keep and not checkpoint.is_root:
                estimated_size = len(checkpoint.tokens) * 4
                self.total_memory_bytes -= estimated_size
                self.checkpoints_evicted += 1
        
        self.conversations[conversation_id] = to_keep
    
    def get_stats(self) -> Dict[str, float]:
        """Get cache statistics."""
        hit_rate = self.total_hits / (self.total_hits + self.total_misses) if (self.total_hits + self.total_misses) > 0 else 0.0
        
        return {
            "hit_rate": hit_rate,
            "total_checkpoints": self.total_checkpoints,
            "checkpoints_created": self.checkpoints_created,
            "checkpoints_evicted": self.checkpoints_evicted,
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "conversations": len(self.conversations),
            "root_checkpoints": len(self.root_checkpoints),
            "total_memory_mb": self.total_memory_bytes / (1024 * 1024),
            "max_memory_mb": self.config.max_memory_bytes / (1024 * 1024),
        }
    
    def reset(self) -> None:
        """Reset cache state and statistics."""
        self.conversations.clear()
        self.root_checkpoints.clear()
        self.total_memory_bytes = 0
        self.total_checkpoints = 0
        self.total_hits = 0
        self.total_misses = 0
        self.checkpoints_created = 0
        self.checkpoints_evicted = 0