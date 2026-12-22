import json
from typing import Any, Dict, List
import abc
import uuid
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from utils.utils import _extract_json_block, file_to_string

class ExperiencePool:
    """
    Coordinates memory storage, distillation, and retrieval, integrating memory backend,
    vector embedding model, and large language model to provide a complete solution
    for managing and utilizing agent experiences.
    """

    def __init__(self, memory_backend, llm, embedding_model, problem_cfg=None, experience_filter="all"):
        """
        Initialize the experience pool.

        Args:
            memory_backend: Memory backend for storage
            llm: Large language model interface
            embedding_model: Vector embedding model
            problem_cfg: Problem configuration
            experience_filter: Experience filtering mode, options:
                - "all": Store all experiences (success + failure)
                - "success_only": Store only successful experiences
                - "failure_only": Store only failed experiences
        """
        self.memory_backend = memory_backend
        self.llm = llm
        self.embedding_model = embedding_model
        self.prompt_dir = Path("prompts/common")
        self.problem_cfg = problem_cfg
        self.experience_filter = experience_filter

    def judge_trajectory(self, trajectory):
        """
        Judge whether the operator was successful based on the generated trajectory information.
        """
        if not trajectory:
            return False

        offspring = (trajectory or {}).get("offspring") or {}
        objective = offspring.get("objective")
        if objective is None:
            return False

        parents = trajectory.get("parents") or []
        parent_objs = [
            p.get("objective")
            for p in parents
            if isinstance(p, dict) and p.get("objective") is not None
        ]

        # When no parent information exists, consider it successful as long as there's an objective value.
        if not parent_objs:
            return True

        try:
            objective_type = (trajectory.get("objective_type") or "min").lower()
        except AttributeError:
            objective_type = "min"

        try:
            objective_val = float(objective)
        except (TypeError, ValueError):
            return False

        try:
            parent_vals = [float(val) for val in parent_objs]
        except (TypeError, ValueError):
            return False

        tolerance = 1e-9
        if objective_type == "max":
            baseline = max(parent_vals)
            return objective_val > baseline + tolerance
        else:
            baseline = min(parent_vals)
            return objective_val < baseline - tolerance
    
    def distill_trajectory(self, query, trajectory):
        is_success = self.judge_trajectory(trajectory)
        status_text = "successful" if is_success else "unsuccessful"
        trajectory_json = json.dumps(trajectory, ensure_ascii=False, indent=2)

        if self.llm is None:
            distilled_items = [{
                "status": status_text,
                "reason": "LLM unavailable; storing raw trajectory summary.",
                "trajectory": trajectory
            }]
            return is_success, json.dumps(distilled_items, ensure_ascii=False)
        
        system_prompt = file_to_string(self.prompt_dir/"system_reflector.txt")

        # If problem configuration exists, format system_prompt
        if self.problem_cfg:
            # Read function description from problem configuration directory
            problem_prompt_path = Path("prompts") / self.problem_cfg.problem_name
            func_desc_path = problem_prompt_path / "func_desc.txt"
            func_desc = file_to_string(str(func_desc_path)) if func_desc_path.exists() else "No function description available."

            system_prompt = system_prompt.format(
                problem_desc=self.problem_cfg.description,
                func_desc=func_desc
            )

        if is_success:
            user_prompt = file_to_string(self.prompt_dir/"user_reflector_success.txt").format(
                query=query,
                trajectory=trajectory_json
            )
        else:
            user_prompt = file_to_string(self.prompt_dir/"user_reflector_fail.txt").format(
                query=query,
                trajectory=trajectory_json
            )


        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        response = self.llm._chat_completion_api(
            messages,
            temperature=1.0
        )
        # Extract JSON content
        json_text = _extract_json_block(response)
        if isinstance(json_text, str):
            json_text = json_text.strip()
        else:
            json_text = json.dumps(json_text, ensure_ascii=False)

        # Validate JSON format
        try:
            parsed_json = json.loads(json_text)
            # Ensure it's in list format
            if not isinstance(parsed_json, list):
                parsed_json = [parsed_json]
            # Re-serialize to ensure correct format
            json_text = json.dumps(parsed_json, ensure_ascii=False)
        except (json.JSONDecodeError, TypeError) as e:
            # JSON parsing failed, use fallback solution
            print(f"Warning: Failed to parse LLM reflection output: {e}")
            print(f"Raw response: {response[:500]}...")
            print(f"Extracted JSON: {json_text[:500]}...")

            fallback = [{
                "summary": "Trajectory analysis unavailable due to invalid LLM output.",
                "recommendations": ["Review LLM output format", "Check system_reflector.txt prompt"],
                "applicable_when": "LLM parsing failure - please check the reflection prompt"
            }]
            json_text = json.dumps(fallback, ensure_ascii=False)

        return is_success, json_text

    def add_experience(self, query, trajectory):
        """
        Add a new experience to the memory repository.
        """
        if not query or not query.strip() or not trajectory:
            return

        if self.embedding_model is None or self.memory_backend is None:
            return

        clean_query = query.strip()

        # Extract operator_goal from trajectory
        operator_goal = trajectory.get("operator_goal", "unknown")

        is_success, distilled_memories = self.distill_trajectory(clean_query, trajectory)

        # Filter experiences based on experience_filter (for ablation studies)
        if self.experience_filter == "success_only" and not is_success:
            return  # Store only successful experiences, skip failures
        elif self.experience_filter == "failure_only" and is_success:
            return  # Store only failed experiences, skip successes
        # "all" mode does not filter, continue storing

        # Parse vector representation
        try:
            query_embedding = self.embedding_model.encode(clean_query)
        except Exception:
            return
        if hasattr(query_embedding, "tolist"):
            query_embedding = query_embedding.tolist()

        distilled_payload = distilled_memories
        if not isinstance(distilled_payload, str):
            try:
                distilled_payload = json.dumps(distilled_payload, ensure_ascii=False)
            except TypeError:
                distilled_payload = str(distilled_payload)

        trajectory_payload = json.dumps(trajectory, ensure_ascii=False, default=str)

        # Prepare experience data for storage.
        experience_to_add = {
            "embedding": query_embedding,
            "metadata": {
                "query": clean_query,
                "trajectory": trajectory_payload,
                "distilled_items": distilled_payload,
                "is_success": is_success,
                "operator_goal": operator_goal,  # Record which operator generated this experience
                "n_retrieves": 0,  # Record the number of times this memory has been used
                "score": 0,  # Record the score of this memory
            },
            "document": clean_query,
        }

        self.memory_backend.add([experience_to_add])

    def retrieve_memories(self, query, operator_goal, k=3):
        """
        Retrieve the top k most relevant memories for a given query.
        Narrow the search scope by operator_goal and return the top k most relevant experiences based on query.

        Args:
            query (str): Query for retrieving relevant memories (excluding operator_goal information).
            operator_goal (str): Operator goal for filtering memories.
            k (int): Number of memories to return.

        Returns:
            List[Dict]: List of the k most relevant memories.
        """
        if not query or not query.strip() or self.embedding_model is None or self.memory_backend is None:
            return []

        clean_query = query.strip()
        try:
            query_embedding = self.embedding_model.encode(clean_query)
        except Exception:
            return []
        if hasattr(query_embedding, "tolist"):
            query_embedding = query_embedding.tolist()

        # Retrieve enough memories for filtering
        initial_k = max(k * 10, 50)
        all_memories = self.memory_backend.query(query_embedding, initial_k)

        if not all_memories:
            return []

        # Filter memories by operator_goal
        filtered_memories = []
        for memory in all_memories:
            memory_operator_goal = memory.get("operator_goal", "unknown")
            if memory_operator_goal == operator_goal:
                filtered_memories.append(memory)

        # If no matching memories, return empty list
        if not filtered_memories:
            return []

        # Take the top k memories (already sorted by similarity)
        selected_memories = filtered_memories[:k]

        # Update n_retrieves count for selected memories
        for memory in selected_memories:
            memory_id = memory.get("_id")
            if memory_id:
                current_n_retrieves = memory.get("n_retrieves", 0)
                self.memory_backend.update(memory_id, {"n_retrieves": current_n_retrieves + 1})

        return selected_memories

    def update_memory_score(self, memory, improved):
        """
        Update the score of a specified memory.

        Args:
            memory (Dict): Memory object returned from retrieve_memories, must contain _id and score fields.
            improved (bool): Whether this memory led to algorithm improvement. True means score+1, False means score-1.
                            If score becomes negative, delete this experience.
        """
        if not memory or self.memory_backend is None:
            return

        memory_id = memory.get("_id")
        if not memory_id:
            return

        current_score = memory.get("score", 0)
        new_score = current_score + (1 if improved else -1)

        # If score becomes negative, delete this experience
        if new_score < 0:
            self.memory_backend.delete(memory_id)
        else:
            self.memory_backend.update(memory_id, {"score": new_score})



class MemoryBackend(abc.ABC):
    """
    Abstract base class for memory backends.

    This class defines the interface that all memory backends must implement,
    providing a unified approach for adding and querying memories,
    allowing different storage solutions to be used interchangeably.
    """

    @abc.abstractmethod
    def add(self, items: List[Dict]):
        """
        Add a batch of memory entries to the backend.

        Args:
            items (List[Dict]): List of dictionaries, each representing a memory entry.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def query(self, query_embedding: List[float], k: int) -> List[Dict]:
        """
        Query the top k memories most similar to the given vector.

        Args:
            query_embedding (List[float]): Vector representation of the query.
            k (int): Number of entries to return.

        Returns:
            List[Dict]: List of the k most similar memory entries.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def update(self, memory_id: str, updates: Dict):
        """
        Update the metadata of a memory entry with the specified ID.

        Args:
            memory_id (str): Unique identifier of the memory entry.
            updates (Dict): Dictionary of fields to update.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def delete(self, memory_id: str):
        """
        Delete a memory entry with the specified ID.

        Args:
            memory_id (str): Unique identifier of the memory entry.
        """
        raise NotImplementedError


"""JSON file-based memory backend."""
class JSONMemoryBackend(MemoryBackend):
    """
    Lightweight backend that stores memories using JSON files.

    This implementation is primarily for testing and development, storing memories in simple JSON files
    and performing queries via cosine similarity. Not recommended for production use due to performance limitations.
    """

    def __init__(self, filepath: str):
        """
        Initialize JSONMemoryBackend.

        Args:
            filepath (str): Path to the JSON file for storing memory data.
        """
        self.filepath = filepath
        self.data = self._load()

    def _load(self) -> List[Dict]:
        """Load memories from JSON file."""
        try:
            with open(self.filepath, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            return []

    def _save(self):
        """Write memories to JSON file."""
        with open(self.filepath, "w") as f:
            json.dump(self.data, f, indent=4)

    def add(self, items: List[Dict]):
        """
        Append a batch of memory entries to the JSON file.

        Args:
            items (List[Dict]): List of memories to be written.
        """
        # Add unique ID to each item
        for item in items:
            if "_id" not in item:
                item["_id"] = str(uuid.uuid4())
        self.data.extend(items)
        self._save()

    def query(self, query_embedding: List[float], k: int) -> List[Dict]:
        """
        Retrieve the top k most similar entries from the JSON file using cosine similarity.

        Args:
            query_embedding (List[float]): Vector representation of the query.
            k (int): Number of results to return.

        Returns:
            List[Dict]: Metadata of the k most similar memory entries, each dictionary contains _id field and original metadata.
        """
        if not self.data:
            return []

        embeddings = np.array([item["embedding"] for item in self.data])
        query_embedding_np = np.array(query_embedding).reshape(1, -1)

        similarities = cosine_similarity(query_embedding_np, embeddings)[0]

        # Get the indices of the top k highest similarities.
        top_k_indices = np.argsort(similarities)[-k:][::-1]

        # Return results containing _id and metadata
        return [{"_id": self.data[i]["_id"], **self.data[i]["metadata"]} for i in top_k_indices]

    def update(self, memory_id: str, updates: Dict):
        """
        Update the metadata of a memory entry with the specified ID.

        Args:
            memory_id (str): Unique identifier of the memory entry.
            updates (Dict): Dictionary of fields to update.
        """
        for item in self.data:
            if item.get("_id") == memory_id:
                # Update metadata
                item["metadata"].update(updates)
                self._save()
                return

    def delete(self, memory_id: str):
        """
        Delete a memory entry with the specified ID from the JSON file.

        Args:
            memory_id (str): Unique identifier of the memory entry.
        """
        for i, item in enumerate(self.data):
            if item.get("_id") == memory_id:
                del self.data[i]
                self._save()
                return
