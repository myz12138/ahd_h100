"""
Evolutionary Algorithm
1. Selection Strategies
2. Population Management
3. Evolution Operators
"""

import json
import logging
import numpy as np
import random
import re
import time
import concurrent.futures
from pathlib import Path
import os
from joblib import Parallel, delayed
import subprocess
import uuid
import shutil
from utils.utils import file_to_string, save_json, compute_r1, compute_correlation_length, _ensure_required_imports, _parse_objective

# ============= Part 1: Selection Strategies =============

class SelectionStrategies:
    """Collection of all selection strategies"""
    
    @staticmethod
    def prob_rank(population, m):
        """
        Probability-based rank selection
        Higher rank individuals have higher probability of being selected
        """
        ranks = [i for i in range(len(population))]
        probs = [1 / (rank + 1 + len(population)) for rank in ranks]
        parents = random.choices(population, weights=probs, k=m)
        return parents
    
    @staticmethod
    def equal(population, m):
        """Equal probability random selection"""
        parents = random.choices(population, k=m)
        return parents
    
    @staticmethod
    def roulette_wheel(population, m):
        """
        Roulette wheel selection
        Better fitness individuals have higher probability of being selected
        """
        fitness_values = [1 / (fit['objective'] + 1e-6) for fit in population]
        fitness_sum = sum(fitness_values)
        probs = [fit / fitness_sum for fit in fitness_values]
        parents = random.choices(population, weights=probs, k=m)
        return parents
    
    @staticmethod
    def tournament(population, m, tournament_size=2):
        """
        Tournament selection
        Randomly select tournament_size individuals from population each time, choose the best
        """
        parents = []
        while len(parents) < m:
            tournament = random.sample(population, tournament_size)
            tournament_fitness = [fit['objective'] for fit in tournament]
            winner = tournament[tournament_fitness.index(min(tournament_fitness))]
            parents.append(winner)
        return parents
    
    @classmethod
    def get_selection_method(cls, method_name):
        """Get selection strategy by method name"""
        methods = {
            'prob_rank': cls.prob_rank,
            'equal': cls.equal,
            'roulette_wheel': cls.roulette_wheel,
            'tournament': cls.tournament
        }
        
        if method_name not in methods:
            raise ValueError(f"Unknown selection method: {method_name}")
        
        return methods[method_name]


# ============= Part 2: Population Management Strategies =============

class PopulationManagement:
    """Collection of all population management strategies"""
    
    @staticmethod
    def pop_greedy(population, size):
        """
        Greedy population management
        Keep the size individuals with best fitness
        """
        import heapq
        
        # Filter out individuals with None objective
        pop = [individual for individual in population if individual['objective'] is not None]
        if size > len(pop):
            size = len(pop)
        
        # Deduplicate: keep only one individual for same objective
        unique_pop = [] 
        unique_objectives = []
        for individual in pop:
            if individual['objective'] not in unique_objectives:
                unique_pop.append(individual)
                unique_objectives.append(individual['objective'])
        
        # Select the best size individuals
        pop_new = heapq.nsmallest(size, unique_pop, key=lambda x: x['objective'])
        return pop_new
    
    @staticmethod
    def ls_greedy(population, new, temperature=None):
        """
        Local search greedy management
        Replace if new individual is better
        """
        if (new['objective'] is not None) and (len(population) == 0 or new['objective'] < population[0]['objective']):
            population[0] = new
        return
    
    @staticmethod
    def ls_sa(population, new, temperature):
        """
        Local search simulated annealing management
        Accept new solutions using Metropolis criterion
        """
        import math
        
        def acceptance_probability(old_cost, new_cost, temp):
            if new_cost < old_cost:
                return 1.0
            return math.exp(((old_cost - new_cost) / old_cost) / temp)
        
        current_best = population[0]
        
        if (new['objective'] is not None) and (
            len(population) == 0 or 
            acceptance_probability(current_best['objective'], new['objective'], temperature) > random.random()
        ):
            population[0] = new
        
        return
    
    @classmethod
    def get_management_method(cls, method_name):
        """Get population management strategy by method name"""
        methods = {
            'pop_greedy': cls.pop_greedy,
            'ls_greedy': cls.ls_greedy,
            'ls_sa': cls.ls_sa
        }
        
        if method_name not in methods:
            raise ValueError(f"Unknown management method: {method_name}")
        
        return methods[method_name]


# ============= Part 3: Evolution Operators =============

class EvolutionOperators:
    """
    Unified evolution operator class
    """
    
    def __init__(self, llm, problem_cfg):
        """
        Initialize evolution operators
        """
        self.llm = llm
        self.problem = problem_cfg.problem_name
        self.problem_desc = problem_cfg.description
        self.problem_size = problem_cfg.problem_size
        self.func_name = problem_cfg.func_name
        self.obj_type = problem_cfg.obj_type
        self.problem_type = problem_cfg.problem_type
        self.init_prompt()

    def init_prompt(self):
        """Initialize prompts from prompts files"""

        prompts_path = Path("prompts")
        prompt_path_suffix = "_black_box" if self.problem_type == "black_box" else ""
        problem_prompt_path = prompts_path / f"{self.problem}{prompt_path_suffix}"

        self.func_signature = file_to_string(str(problem_prompt_path / "func_signature.txt"))
        self.func_desc = file_to_string(str(problem_prompt_path / "func_desc.txt"))
        self.seed_func = file_to_string(str(problem_prompt_path / "seed_func.txt"))

        external_path = problem_prompt_path / "external_knowledge.txt"
        if external_path.exists():
            self.external_knowledge = file_to_string(str(external_path))
        else:
            self.external_knowledge = ""

        self.common_dir = prompts_path / "common"
        self.system_generator = file_to_string(str(self.common_dir / "system_generator.txt")).format(
            func_name=self.func_name,
            problem_desc=self.problem_desc,
            func_desc=self.func_desc
        )
        self.op_desc_dict = {"op1": "create a new algorithm that has a totally different form from the given ones",
                             "op2": "create a new algorithm that has a totally different form from the given ones but can be motivated from them",
                             "op3": "create a new algorithm that has a different form but can be a modified version of the algorithm provided",
                             "op4": "identify the main algorithm parameters and create a new algorithm that has a different parameter settings of the score function provided",
                             "op5": "identify the main components in the function and simplify the components to enhance the generalization to potential out-of-distribution instances"}
        self.op_nparents_dict = {"op1": 2, "op2": 2, "op3": 1, "op4": 1, "op5": 1}

    def _extract_algorithm_and_code(self, response):
        """Extract algorithm description and code from LLM response"""
        # Extract algorithm description
        algorithm_match = re.search(r"\{(.*?)\}", response, re.DOTALL)
        if not algorithm_match:
            raise ValueError("LLM response missing algorithm description block.")
        algorithm = algorithm_match.group(1)
        
        # Extract code
        pattern = r"```python\n(.*?)```"
        match = re.search(pattern, response, re.DOTALL)
        if not match:
            raise ValueError("LLM response missing python code block.")
        code = match.group(1)

        if len(algorithm) == 0 or len(code) == 0:
            raise ValueError("Failed to extract algorithm or code from LLM response.")
        
        return code, algorithm

    def init(self, seed=True):
        # Prepare external knowledge section
        ext_knowledge = self.external_knowledge if self.external_knowledge else "No additional domain knowledge provided."

        if seed:
            user = file_to_string(str(self.common_dir / "user_init.txt")).format(
                seed_func=self.seed_func,
                external_knowledge=ext_knowledge
            )
        else:
            user = file_to_string(str(self.common_dir / "user_init.txt")).format(
                seed_func=self.func_signature,
                external_knowledge=ext_knowledge
            )

        messages = [{"role": "system", "content": self.system_generator}, {"role": "user", "content": user}]
        response = self.llm._chat_completion_api(
            messages,
            temperature=1.0
        )
        code_all, algorithm = self._extract_algorithm_and_code(response)

        return code_all, algorithm
    

    def operate(self, id, parents, processed_memories):
        """
        Operator 1: Create a completely different form of new algorithm
        Operator 2: Create new algorithm based on common backbone ideas
        Operator 3: Create modified version
        Operator 4: Parameter adjustment
        Operator 5: Simplify to enhance generalization

        Args:
            id: Operator ID
            parents: List of parent individuals
            processed_memories: Processed experience dictionary containing 'success_exp' and 'fail_exp' fields
        """
        # Format parent algorithms with clear structure
        prompt_indiv = ""
        for i in range(len(parents)):
            prompt_indiv += f"\n**Parent Algorithm {i+1}**\n"
            prompt_indiv += f"Description: {{{parents[i]['algorithm']}}}\n"
            prompt_indiv += f"Code:\n```python\n{parents[i]['code']}\n```\n"

        user_op_prompt = file_to_string(str(self.common_dir / "user_operate.txt")).format(
            n_parents=len(parents),
            prompt_indiv=prompt_indiv,
            success_exp=processed_memories['success_exp'],
            fail_exp=processed_memories['fail_exp'],
            op_desc=self.op_desc_dict[id]
        )

        messages = [{"role": "system", "content": self.system_generator}, {"role": "user", "content": user_op_prompt}]
        response = self.llm._chat_completion_api(
            messages,
            temperature=1.0
        )
        code_all, algorithm = self._extract_algorithm_and_code(response)

        return code_all, algorithm
    
# ============= Part 4: Evaluation Interface =============

class EvaluationTracker:
    """
    Thread-safe evaluation tracker that records evaluation count, cumulative tokens, and objective values
    Used to generate curve data for tokens vs evaluation count and objective vs evaluation count
    """
    def __init__(self, llm_interface=None, obj_type="min"):
        import threading
        self._lock = threading.Lock()
        self._llm = llm_interface  # LLM interface for getting token statistics
        self._obj_type = obj_type  # Optimization type: min or max
        self._stats = {
            "total_evaluations": 0,      # Total evaluation count
            "successful_evaluations": 0,  # Successful evaluation count
            "failed_evaluations": 0,      # Failed evaluation count (including timeout and exceptions)
            "timeout_evaluations": 0,     # Timeout evaluation count
        }
        # Record curve data
        self._curve_data = []
        self._best_obj = None  # Current best objective value
    
    def _get_current_tokens(self):
        """Get current accumulated token count"""
        if self._llm is not None and hasattr(self._llm, 'get_token_usage'):
            usage = self._llm.get_token_usage()
            return usage.get('total_tokens', 0)
        return 0
    
    def _update_best_obj(self, obj):
        """Update best objective value"""
        if obj is None:
            return
        if self._best_obj is None:
            self._best_obj = obj
        elif self._obj_type == "min":
            self._best_obj = min(self._best_obj, obj)
        else:
            self._best_obj = max(self._best_obj, obj)
    
    def add_success(self, objective=None):
        """Record a successful evaluation"""
        with self._lock:
            self._stats["total_evaluations"] += 1
            self._stats["successful_evaluations"] += 1
            self._update_best_obj(objective)
            # Record data point
            self._curve_data.append({
                "eval_count": self._stats["total_evaluations"],
                "cumulative_tokens": self._get_current_tokens(),
                "objective": objective,
                "best_objective": self._best_obj
            })
    
    def add_failure(self, is_timeout=False):
        """Record a failed evaluation"""
        with self._lock:
            self._stats["total_evaluations"] += 1
            self._stats["failed_evaluations"] += 1
            if is_timeout:
                self._stats["timeout_evaluations"] += 1
            # Record data point (objective is None on failure)
            self._curve_data.append({
                "eval_count": self._stats["total_evaluations"],
                "cumulative_tokens": self._get_current_tokens(),
                "objective": None,
                "best_objective": self._best_obj
            })
    
    def get_stats(self):
        """Get current evaluation statistics"""
        with self._lock:
            return self._stats.copy()
    
    def get_curve_data(self):
        """
        Get curve data: how tokens and objective values change with evaluation count
        
        Returns:
            list: List of data points, each containing eval_count, cumulative_tokens, objective, best_objective
        """
        with self._lock:
            return self._curve_data.copy()
    
    def reset(self):
        """Reset statistics"""
        with self._lock:
            self._stats = {
                "total_evaluations": 0,
                "successful_evaluations": 0,
                "failed_evaluations": 0,
                "timeout_evaluations": 0,
            }
            self._curve_data = []
            self._best_obj = None
    
    def __repr__(self):
        stats = self.get_stats()
        return (f"EvaluationTracker(total={stats['total_evaluations']}, "
                f"success={stats['successful_evaluations']}, "
                f"failed={stats['failed_evaluations']}, "
                f"timeout={stats['timeout_evaluations']}, "
                f"best_obj={self._best_obj}, "
                f"data_points={len(self._curve_data)})")

class EvolutionInterface:
    """
    Unified interface for evolutionary algorithm
    Responsible for population initialization, operator invocation, parallel evaluation, etc.
    """
    
    def __init__(
        self,
        pool,
        init_pop_size,
        pop_size,
        llm_interface,
        problem_cfg,
        selection_method,
        management_method,
        n_proc=1,
        timeout=60,
        project_root=None
    ):
        """
        Initialize evolution interface
        Args:
            pop_size: Population size
            m: Number of parents during crossover
            llm_interface: LLM interface
            problem_cfg: Problem configuration
            selection_method: Selection strategy
            management_method: Population management strategy
            n_proc: Number of parallel processes
            timeout: Evaluation timeout
            project_root: Project root directory for locating problem scripts
        """
        self.init_pop_size = init_pop_size
        self.pop_size = pop_size
        self.problem_cfg = problem_cfg
        self.n_proc = n_proc
        self.timeout = timeout
        self.project_root = project_root if project_root else Path(__file__).resolve().parent
        self.problem_name = problem_cfg.problem_name
        self.problem_type = problem_cfg.problem_type
        self.problem_size = problem_cfg.problem_size
        self.problem_dir = self.project_root / "problems" / self.problem_name
        self.gpt_file = self.problem_dir / "gpt.py"
        self.eval_mode = "train"
        self.id_counter = 0

        # Initialize evolution operators
        self.operators = EvolutionOperators(llm_interface, problem_cfg)
        
        # Get selection and management strategies
        self.select = SelectionStrategies.get_selection_method(selection_method)
        self.manage = PopulationManagement.get_management_method(management_method)

        # Experience pool instance
        self.exp_pool = pool
        
        # Initialize evaluation tracker, pass LLM interface to get token statistics
        self.eval_tracker = EvaluationTracker(llm_interface, obj_type=problem_cfg.obj_type)
    
    def _run_code(self, code: str) -> float:
        """
        Write generated code to an independent temporary working directory and call evaluation script, return objective value.
        Using temporary directory avoids file conflicts between multiple threads/processes.
        """
        if not code or not code.strip():
            raise ValueError("Generated code is empty, cannot evaluate.")

        code = _ensure_required_imports(code)

        # Create unique temporary working directory
        temp_id = uuid.uuid4().hex[:8]
        temp_dir = self.problem_dir / f"temp_eval_{temp_id}"
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Write code to gpt.py in temporary directory
            temp_gpt_file = temp_dir / "gpt.py"
            temp_gpt_file.write_text(code.rstrip() + "\n", encoding="utf-8")

            # Copy evaluation script to temporary directory
            eval_script_name = "eval_black_box.py" if self.problem_type == "black_box" else "eval.py"
            eval_script = self.problem_dir / eval_script_name
            if not eval_script.exists():
                raise FileNotFoundError(f"Evaluation script does not exist: {eval_script}")

            temp_eval_script = temp_dir / eval_script_name
            shutil.copy2(eval_script, temp_eval_script)

            # If dataset directory exists, create symbolic link (avoid copying large amounts of data)
            dataset_dir = self.problem_dir / "dataset"
            if dataset_dir.exists():
                temp_dataset_link = temp_dir / "dataset"
                if not temp_dataset_link.exists():
                    temp_dataset_link.symlink_to(dataset_dir.resolve())

            # If checkpoints directory exists, create symbolic link (avoid copying large amounts of data)
            checkpoints_dir = self.problem_dir / "checkpoints"
            if checkpoints_dir.exists():
                temp_checkpoints_link = temp_dir / "checkpoints"
                if not temp_checkpoints_link.exists():
                    temp_checkpoints_link.symlink_to(checkpoints_dir.resolve())

            # Copy other files that might be needed (such as gen_inst.py)
            for support_file in ["gen_inst.py", "__init__.py", "gls.py", "branch.py", "utils.py", "aco.py", "lns.py",
                                 "train_n20.py", "train_n100.py", "TSPEnv.py", "TSPModel.py", "TSPTrainer.py", "TSPTester.py", "TSProblemDef.py",
                                 "CVRPEnv.py", "CVRPModel.py", "CVRPTrainer.py", "CVRPTester.py", "CVRProblemDef.py",
                                 "VRPEnv.py", "VRPModel.py", "VRPTrainer.py", "VRPTester.py"]:
                src_file = self.problem_dir / support_file
                if src_file.exists():
                    shutil.copy2(src_file, temp_dir / support_file)

            env = os.environ.copy()
            existing_py = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{self.project_root}:{existing_py}" if existing_py else str(self.project_root)

            command = [
                "python",
                "-u",
                str(temp_eval_script),
                str(self.problem_size),
                str(self.project_root),
                self.eval_mode,
            ]

            process = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.timeout,
                env=env,
                cwd=str(temp_dir),  # Run in temporary directory
                check=False,
            )
            output = process.stdout or ""
            if process.returncode != 0:
                raise RuntimeError(
                    f"Evaluation script execution failed (exit {process.returncode}). Output:\n{output.strip()}"
                )

            return _parse_objective(output)

        finally:
            # Clean up temporary directory
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)

    def check_duplicate(self, population, code):
        """Check if code is duplicate"""
        for ind in population:
            if code == ind['code']:
                return True
        return False

    def check_improvement(self, parents, offspring):
        """
        Determine if offspring brings improvement compared to parents

        Args:
            parents: List of parent individuals
            offspring: Offspring individual

        Returns:
            bool: True indicates improvement, False indicates no improvement or unable to determine
        """
        if not parents or not offspring:
            return False

        offspring_obj = offspring.get('objective')
        if offspring_obj is None:
            return False

        # Get all valid parent objectives
        parent_objectives = []
        for parent in parents:
            if isinstance(parent, dict) and parent.get('objective') is not None:
                try:
                    parent_objectives.append(float(parent['objective']))
                except (TypeError, ValueError):
                    continue

        if not parent_objectives:
            return False

        # Determine improvement based on optimization type
        try:
            offspring_obj_val = float(offspring_obj)
        except (TypeError, ValueError):
            return False

        obj_type = getattr(self.problem_cfg, 'obj_type', 'min').lower()

        if obj_type == 'max':
            # Maximization: offspring is greater than all parents
            return offspring_obj_val > max(parent_objectives)
        else:
            # Minimization: offspring is less than all parents
            return offspring_obj_val < min(parent_objectives)

    def _make_individual_id(self, operator, parents=None):
        self.id_counter += 1
        parent_ids = []
        for p in parents or []:
            if not isinstance(p, dict):
                parent_ids.append(p)
                continue
            pid = p.get('id')
            if isinstance(pid, dict) and 'uid' in pid:
                parent_ids.append(pid['uid'])
            else:
                parent_ids.append(pid)
        return {
            'uid': self.id_counter,
            'operator': operator,
            'parents': parent_ids
        }

    def build_query(self, opertor_desc, parents):
        """
        Construct query text for experience retrieval, combining operator intent with parent core information
        """
        # Parent summaries
        parent_summaries = []
        for idx, parent in enumerate(parents or [], 1):
            obj_val = parent.get("objective")
            algorithm_desc = parent.get("algorithm") or ""
            algorithm_desc = re.sub(r"\s+", " ", algorithm_desc).strip()
            if len(algorithm_desc) > 400:
                algorithm_desc = algorithm_desc[:400] + " ..."

            meta_bits = []
            if obj_val is not None:
                meta_bits.append(f"objective={obj_val}")

            meta_prefix = "; ".join(meta_bits) if meta_bits else "meta=unknown"
            parent_summaries.append(f"Parent {idx} ({meta_prefix}): {algorithm_desc}")

        if not parent_summaries:
            parent_summaries.append("Parents: none selected")

        query_lines = parent_summaries
        return "\n".join(query_lines)

    def process_memories(self, memories):
        """
        Process retrieved experiences, separating successful and failed experiences

        Args:
            memories: List of retrieved memories

        Returns:
            dict: Dictionary containing 'success_exp' and 'fail_exp' fields
        """
        if not memories:
            return {
                'success_exp': "No successful experience retrieved.",
                'fail_exp': "No failed experience retrieved."
            }

        success_summaries = []
        fail_summaries = []

        for memory in memories:
            distilled_raw = memory.get("distilled_items")
            is_success = memory.get("is_success", False)

            if not distilled_raw:
                continue

            # Serialize experience content
            if isinstance(distilled_raw, (list, dict)):
                try:
                    serialized = json.dumps(distilled_raw, ensure_ascii=False)
                except TypeError:
                    serialized = str(distilled_raw)
            else:
                serialized = str(distilled_raw)

            serialized = serialized.strip()
            if not serialized:
                continue

            # Parse list-formatted experiences
            if serialized.startswith("[") and serialized.endswith("]"):
                try:
                    parsed = json.loads(serialized)
                    for item in parsed:
                        if isinstance(item, (dict, list)):
                            item_str = json.dumps(item, ensure_ascii=False)
                        else:
                            item_str = str(item)

                        if is_success:
                            success_summaries.append(item_str)
                        else:
                            fail_summaries.append(item_str)
                    continue
                except json.JSONDecodeError:
                    pass

            # Add to corresponding list
            if is_success:
                success_summaries.append(serialized)
            else:
                fail_summaries.append(serialized)

        success_exp = "\n".join(success_summaries) if success_summaries else "No successful experience retrieved."
        fail_exp = "\n".join(fail_summaries) if fail_summaries else "No failed experience retrieved."

        return {
            'success_exp': success_exp,
            'fail_exp': fail_exp
        }

    def build_trajectory(self, parents, offspring):
        if not isinstance(offspring, dict):
            return None

        objective_type = getattr(self.problem_cfg, "obj_type", "min")
        parent_infos = []
        parent_objectives = []

        for parent in parents or []:
            if not isinstance(parent, dict):
                continue

            parent_obj = parent.get("objective")
            try:
                parent_obj_val = float(parent_obj) if parent_obj is not None else None
            except (TypeError, ValueError):
                parent_obj_val = None

            if parent_obj_val is not None:
                parent_objectives.append(parent_obj_val)

            parent_infos.append({
                "objective": parent_obj_val,
                "algorithm": (parent.get("algorithm") or "")[:400]
            })

        offspring_obj = offspring.get("objective")
        try:
            offspring_obj_val = float(offspring_obj) if offspring_obj is not None else None
        except (TypeError, ValueError):
            offspring_obj_val = None

        raw_id = offspring.get("id") or {}
        operator_name = raw_id.get("operator")
        operator_desc = self.operators.op_desc_dict.get(operator_name, "")

        if parent_objectives:
            if str(objective_type).lower() == "max":
                baseline = max(parent_objectives)
                improvement = offspring_obj_val - baseline if offspring_obj_val is not None else None
            else:
                baseline = min(parent_objectives)
                improvement = baseline - offspring_obj_val if offspring_obj_val is not None else None
        else:
            baseline = None
            improvement = None

        trajectory = {
            "operator_goal": operator_desc,
            "parents": parent_infos,
            "offspring": {
                "objective": offspring_obj_val,
                "algorithm": (offspring.get("algorithm") or "")[:400]
            },
            "objective_type": objective_type,
            "best_parent_objective": baseline,
            "improvement": improvement,
            "problem_name": self.problem_name
        }
        return trajectory
    
    def add_experience(self, query, parents, offspring):
        if not self.exp_pool or not query or not query.strip():
            return

        trajectory = self.build_trajectory(parents, offspring)

        if not trajectory:
            return

        try:
            self.exp_pool.add_experience(query, trajectory)
        except Exception as exc:
            logging.warning("Failed to add experience: %s", exc)
        return

    def update_retrieved_memories_score(self, memories, parents, offspring):
        """
        Update the score of retrieved memories

        Args:
            memories: List of retrieved memories
            parents: List of parent individuals
            offspring: Offspring individual
        """
        if not self.exp_pool or not memories:
            return

        # Determine if there's improvement
        improved = self.check_improvement(parents, offspring)

        # Update score for each memory
        for memory in memories:
            try:
                self.exp_pool.update_memory_score(memory, improved)
            except Exception as exc:
                logging.warning("Failed to update memory score: %s", exc)

    def _get_algorithm(self, pop, operator):
        """
        Call specified evolution operator to generate new algorithm
        """
        offspring = {
            'algorithm': None,
            'code': None,
            'objective': None,
            'id':None,
            'other_inf': None
        }

        memories = []  # Initialize memories

        # Call corresponding function based on method type and operator name
        if operator == "init":
            parents = None
            query = None
            offspring['code'], offspring['algorithm'] = self.operators.init()

        elif operator in ["op1","op2","op3","op4","op5"]:
            parents = self.select(pop, self.operators.op_nparents_dict[operator])
            op_desc = self.operators.op_desc_dict[operator]
            query = self.build_query(op_desc, parents)

            if self.exp_pool and query:
                memories = self.exp_pool.retrieve_memories(query, operator_goal=op_desc)

            # Process experiences, separating successful and failed experiences
            processed_memories = self.process_memories(memories)
            offspring['code'], offspring['algorithm'] = self.operators.operate(operator, parents, processed_memories)

        else:
            raise ValueError(f"Unknown EoH operator: {operator}")

        parent_records = parents if parents is not None else []
        offspring['id'] = self._make_individual_id(operator, parent_records)

        return parents, query, offspring, memories
    
    def get_offspring(self, pop, operator):
        """
        Get single offspring and evaluate
        """
        # Generate algorithm, handling occasional parsing failures or duplicates
        max_generation_attempts = 5
        max_duplicate_retries = 3
        generation_attempts = 0
        duplicate_attempts = 0
        last_generation_error = None
        p = []
        q = None
        offspring = {}
        retrieved_memories = []  # Save retrieved memories

        while True:
            generation_attempts += 1
            try:
                p, q, offspring, retrieved_memories = self._get_algorithm(pop, operator)
                last_generation_error = None
            except ValueError as exc:
                last_generation_error = str(exc)
                if generation_attempts >= max_generation_attempts:
                    offspring = {
                        'code': '',
                        'objective': None,
                        'algorithm': '',
                        'parents': [],
                        'id': self._make_individual_id(operator, []),
                        'other_inf': {}
                    }
                    retrieved_memories = []
                    break
                else:
                    continue

            code = offspring.get('code', '')
            if self.check_duplicate(pop, code) and duplicate_attempts < max_duplicate_retries:
                duplicate_attempts += 1
                continue
            break
        
        code = offspring.get('code', '')
        
        # Evaluate code
        timed_out = False
        eval_error = None
        evaluation_skipped = False
        if code and code.strip():
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(self._run_code, code)
                try:
                    fitness = future.result(timeout=self.timeout)
                    offspring['objective'] = np.round(fitness, 5) if fitness is not None else None
                    # Record successful evaluation, pass objective value
                    self.eval_tracker.add_success(objective=offspring['objective'])
                except concurrent.futures.TimeoutError:
                    timed_out = True
                    future.cancel()
                    offspring['objective'] = None
                    # Record timeout evaluation
                    self.eval_tracker.add_failure(is_timeout=True)
                    print(f"Code execution timeout, timeout duration: {self.timeout} seconds")
                except Exception as exc:
                    eval_error = str(exc)
                    if isinstance(exc, subprocess.TimeoutExpired):
                        timed_out = True
                        # Record timeout evaluation
                        self.eval_tracker.add_failure(is_timeout=True)
                    else:
                        # Record other error evaluations
                        self.eval_tracker.add_failure(is_timeout=False)
                    offspring['objective'] = None
                    print(f"Code execution error: {eval_error}")
        else:
            offspring['objective'] = None
            evaluation_skipped = True

        # Record code duplicate retry count to other_inf
        if offspring.get('other_inf') is None:
            offspring['other_inf'] = {}
        offspring['other_inf']['duplicate_attempts'] = duplicate_attempts
        offspring['other_inf']['generation_attempts'] = generation_attempts
        if last_generation_error:
            offspring['other_inf']['generation_error'] = last_generation_error
        if evaluation_skipped:
            offspring['other_inf']['evaluation_skipped'] = True

        if timed_out:
            offspring['other_inf']['timeout'] = True
        if eval_error:
            offspring['other_inf']['error'] = eval_error

        self.add_experience(q, p, offspring)

        # Update score of retrieved memories
        if retrieved_memories and p:
            self.update_retrieved_memories_score(retrieved_memories, p, offspring)

        return p, offspring
    
    def get_algorithm(self, pop, operator):
        """
        Generate and evaluate multiple algorithms in parallel
        """
        # print(f"Current population size: {len(pop)}, generation operator: {operator}")
        results = []
        results = Parallel(n_jobs=self.n_proc, prefer="threads")(
            delayed(self.get_offspring)(pop, operator) for _ in range(self.pop_size)
        )
        time.sleep(2)
        
        out_p = []
        out_off = []
        for p, off in results:
            out_p.append(p)
            out_off.append(off)
        
        return out_p, out_off
    
    def population_init(self):
        """
        Generate initial population
        """
        n_create = int(self.init_pop_size/self.pop_size)
        population = []
        
        for i in range(n_create):
            _, pop = self.get_algorithm([], 'init')
            for p in pop:
                population.append(p)
        
        return population

    def save_population(self, population, generation, output_path):
        """
        Save population to file
        """
        filepath = os.path.join(
            output_path,
            f"population_generation_{generation}.json"
        )
        save_json(population, filepath)

    def compute_off_stas(self, op, offs, generation, output_path):
        """
        Compute population statistics
        """
        objs_op = [off.get('objective') for off in offs]
        objs_op_valid = [v for v in objs_op if v is not None]

        r1_val = compute_r1(objs_op_valid)
        l_val = compute_correlation_length(r1_val)
        mean_op = float(np.mean(objs_op_valid)) if len(objs_op_valid) > 0 else None
        var_op = float(np.var(objs_op_valid)) if len(objs_op_valid) > 0 else None

        stats_dict = {"generation": generation,
                    "operator": op,
                    "objectives": objs_op,
                    "r1": r1_val,
                    "l": l_val,
                    "mean": mean_op,
                    "var": var_op}

        save_json(stats_dict, os.path.join(output_path, "history", f"stats_gen_{generation}_{op}.json"))
        
        return objs_op_valid, stats_dict
    
    def add2pop(self, population, offspring):
        """
        Add offspring to population
        Automatically check for duplicate objective values
        """
        dup_obj_count = 0
        for off in offspring:
            # Check for duplicate objectives
            is_duplicate = False
            for ind in population:
                if ind['objective'] == off['objective']:
                    is_duplicate = True
                    dup_obj_count += 1
                    break
            
            if not is_duplicate:
                population.append(off)
                
        return population, dup_obj_count

    def get_best_individual(self, population):
        """
        Get best individual from population
        """
        valid_pop = [ind for ind in population if ind['objective'] is not None]
        if not valid_pop:
            return None
        return min(valid_pop, key=lambda x: x['objective'])

    def save_best_individual(self, individual, generation, output_path):
        """
        Save best individual
        """
        filepath = os.path.join(
            output_path,
            f"best_generation_{generation}.json"
        )
        save_json(individual, filepath)


    def get_statistics(self, population):
        """
        Compute population statistics
        """
        objectives = [ind['objective'] for ind in population if ind['objective'] is not None]
        
        if len(objectives) == 0:
            return {
                'best': None,
                'worst': None,
                'mean': None,
                'std': None,
                'count': 0
            }
        
        return {
            'best': float(np.min(objectives)),
            'worst': float(np.max(objectives)),
            'mean': float(np.mean(objectives)),
            'std': float(np.std(objectives)),
            'count': len(objectives)
        }
    
    def get_evaluation_stats(self):
        """
        Get heuristic evaluation count statistics
        
        Returns:
            dict: Dictionary containing evaluation count statistics
        """
        return self.eval_tracker.get_stats()
    
    def get_tokens_vs_evals_curve(self):
        """
        Get curve data of tokens vs evaluation count
        
        Returns:
            list: List of data points, each containing eval_count and cumulative_tokens
        """
        return self.eval_tracker.get_curve_data()
