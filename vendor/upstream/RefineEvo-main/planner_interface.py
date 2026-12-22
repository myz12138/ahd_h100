"""
Planner Agent Interface
Responsible for dynamic decision-making of exploration/exploitation strategies and improving operators based on population state
"""

from __future__ import annotations
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from utils.utils import file_to_string, _extract_json_block


logger = logging.getLogger(__name__)


class PlannerInterface:
    """
    Planner agent, responsible for:
    1. Analyzing population state (diversity, convergence, etc.)
    2. Deciding exploration/exploitation strategy for current round
    3. Dynamically improving operators to adapt to population changes
    """

    # Operator classification
    EXPLORATION_OPERATORS = ["op1", "op2"]  # Exploration: Create new algorithms
    EXPLOITATION_OPERATORS = ["op3", "op4", "op5"]  # Exploitation: Improve existing algorithms

    def __init__(self, llm, problem_cfg, prompt_dir=None, operator_descriptions={}):
        """
        Initialize planner agent

        Args:
            operator_descriptions: Operator description dictionary, passed from EvolutionOperators
        """
        self.llm = llm
        self.problem_cfg = problem_cfg
        self.prompt_dir = prompt_dir or Path("prompts/common")

        # History records
        self.history = {
            "decisions": [],  # Decision history
            "population_stats": [],  # Population statistics history
            "operator_performance": {op: [] for op in self.EXPLORATION_OPERATORS + self.EXPLOITATION_OPERATORS}
        }

        # Operator descriptions (passed from EvolutionOperators)
        self.operator_descriptions = operator_descriptions

        # Load system prompts
        self.system_planner = file_to_string(str(self.prompt_dir / "system_planner.txt"))
        self.system_improver = file_to_string(str(self.prompt_dir / "system_operator_improver.txt"))
        self.system_evaluator = file_to_string(str(self.prompt_dir / "system_operator_evaluator.txt"))

        # Continuous exploitation threshold: if last k rounds all used "exploitation", force "exploration" this round
        self.explore_after_k_exploit = 5

    def analyze_population(self, population):
        """
        Analyze population state and compute key metrics
        """

        # Extract valid objective values
        objectives = [ind["objective"] for ind in population if ind["objective"] is not None]        
        objectives = np.array(objectives)
        
        # Basic statistics
        stats = {
            "size": len(population),
            "mean_objective": float(np.mean(objectives)),
            "std_objective": float(np.std(objectives)),
            "best_objective": float(np.min(objectives)),
            "worst_objective": float(np.max(objectives)),
        }
        
        # Diversity: normalized standard deviation
        obj_range = stats["worst_objective"] - stats["best_objective"]
        if obj_range > 1e-9:
            stats["diversity"] = float(stats["std_objective"] / obj_range)
        else:
            stats["diversity"] = 0.0
        
        # Convergence rate: computed based on historical data
        if len(self.history["population_stats"]) > 0:
            prev_best = self.history["population_stats"][-1]["best_objective"]
            if prev_best is not None and prev_best != 0:
                improvement = (prev_best - stats["best_objective"]) / abs(prev_best)
                stats["convergence_rate"] = float(improvement)
            else:
                stats["convergence_rate"] = 0.0
        else:
            stats["convergence_rate"] = 0.0
        
        # Improvement potential: based on diversity and convergence rate
        stats["improvement_potential"] = float(
            0.6 * stats["diversity"] + 0.4 * (1.0 if stats["convergence_rate"] > 0.01 else 0.5)
        )
        
        return stats

    def decide_strategy(self, population, generation, strategy="llm"):
        """
        Decide whether to explore or exploit in current round
        """
        # Analyze population state
        stats = self.analyze_population(population)
        self.history["population_stats"].append(stats)

        if strategy == "llm":
            # Call LLM for decision
            decision = self._query_llm_for_strategy(stats, generation)
            # If last k rounds all used "exploitation", force "exploration" this round
            k = self.explore_after_k_exploit
            prev = self.history.get("decisions", [])
            if k > 0 and len(prev) >= k:
                last_k = prev[-k:]
                if all(d.get("decision", {}).get("strategy") == "exploitation" for d in last_k):
                    logger.info(f"Consecutive {k} rounds of 'exploitation', auto-switching to 'exploration' this round")
                    decision = {
                        "strategy": "exploration",
                        "reasoning": f"Auto-switch due to {k} consecutive exploitation",
                        "selected_operators": self.EXPLORATION_OPERATORS,
                        "confidence": 0.7,
                    }
        elif strategy == "random":
            decision = self._random_decision()
        elif strategy == "random_mode":
            decision = self._random_mode_decision()
        elif strategy == "all":
            decision = self._all_decision()
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Record decision
        self.history["decisions"].append({
            "generation": generation,
            "stats": stats,
            "decision": decision
        })
        
        return decision

    def _build_pop_stats(self, stats, generation):
        """Build context information for LLM decision-making"""
        context_parts = [
            f"## Generation {generation} Population Statistics:",
            f"- Population Size: {stats['size']}",
            f"- Best Objective: {stats['best_objective']:.6f}" if stats['best_objective'] is not None else "- Best Objective: N/A",
            f"- Mean Objective: {stats['mean_objective']:.6f}" if stats['mean_objective'] is not None else "- Mean Objective: N/A",
            f"- Std Deviation: {stats['std_objective']:.6f}" if stats['std_objective'] is not None else "- Std Deviation: N/A",
            f"- Diversity Score: {stats['diversity']:.4f}",
            f"- Convergence Rate: {stats['convergence_rate']:.4f}",
            f"- Improvement Potential: {stats['improvement_potential']:.4f}",
            f"",
        ]
        
        # Add historical trend
        if len(self.history["population_stats"]) > 1:
            context_parts.append("## Historical Trend (last 3 generations):")
            for hist_stat in self.history["population_stats"][-3:]:
                context_parts.append(
                    f"- Best: {hist_stat['best_objective']:.6f}, "
                    f"Diversity: {hist_stat['diversity']:.4f}"
                )
            context_parts.append("")
        
        return "\n".join(context_parts)
        
    def _build_operator_context(self):
        """Build operator-related context information"""
        context_parts = []
        context_parts.append("- Exploration Operators (Create new search directions):")
        for op in self.EXPLORATION_OPERATORS:
            desc = self.operator_descriptions.get(op, "No description available")
            context_parts.append(f"- **{op}**: {desc}")
        context_parts.append("")

        context_parts.append("- Exploitation Operators (Refine existing solutions):")
        for op in self.EXPLOITATION_OPERATORS:
            desc = self.operator_descriptions.get(op, "No description available")
            context_parts.append(f"- **{op}**: {desc}")
        context_parts.append("")

        return "\n".join(context_parts)

    def _query_llm_for_strategy(self, stats, generation):
        """
        Call LLM to make exploration/exploitation decision
        """
        pop_stats = self._build_pop_stats(stats, generation)
        operator_context = self._build_operator_context()

        user_prompt = file_to_string(str(self.prompt_dir/"user_sel_ops.txt")).format(
            pop_stats=pop_stats,
            ops_desc=operator_context,
            exploration_ops=self.EXPLORATION_OPERATORS,
            exploitation_ops=self.EXPLOITATION_OPERATORS
        )

        messages = [
            {"role": "system", "content": self.system_planner},
            {"role": "user", "content": user_prompt}
        ]
            
        response = self.llm._chat_completion_api(messages, temperature=1.0)
            
        # Parse JSON response
        json_text = _extract_json_block(response)
        decision_list = json.loads(json_text)
        decision = decision_list[0]
            
        # Validate decision format
        if "strategy" not in decision or "selected_operators" not in decision:
            return self._heuristic_decision()
            
        # Ensure selected operators are valid
        valid_ops = self.EXPLORATION_OPERATORS + self.EXPLOITATION_OPERATORS
        decision["selected_operators"] = [
            op for op in decision["selected_operators"] if op in valid_ops
        ]
            
        if not decision["selected_operators"]:
            logger.warning(f"No valid operators selected, using heuristic decision")
            return self._heuristic_decision()
            
        return decision

    def _heuristic_decision(self):
        """Heuristic rule-based decision (fallback solution)"""
        logging.info(f"LLM decision failed, using heuristic rules")
        if not self.history["population_stats"]:
            return {
                "strategy": "exploration",
                "reasoning": "Initial generation, need exploration",
                "selected_operators": ["op1", "op2"],
                "confidence": 0.8
            }
        
        stats = self.history["population_stats"][-1]
        diversity = stats["diversity"]
        convergence = stats["convergence_rate"]
        
        # Simple rules:
        # - Low diversity or slow convergence -> Exploration
        # - High diversity and fast convergence -> Exploitation
        if diversity < 0.4 or convergence < 0.03:
            return {
                "strategy": "exploration",
                "reasoning": f"Low diversity ({diversity:.3f}) or slow convergence ({convergence:.3f})",
                "selected_operators": ["op1", "op2"],
                "confidence": 0.7
            }
        else:
            return {
                "strategy": "exploitation",
                "reasoning": f"High diversity ({diversity:.3f}) and good convergence ({convergence:.3f})",
                "selected_operators": ["op3", "op4"],
                "confidence": 0.7
            }

    def _random_decision(self):
        """Random selection-based decision"""
        import random
        selected_operators = random.sample(self.EXPLORATION_OPERATORS + self.EXPLOITATION_OPERATORS, 4)
        return {
            "strategy": "random",
            "reasoning": f"Random select {selected_operators}",
            "selected_operators": selected_operators,
            "confidence": 1.0
        }

    def _all_decision(self):
        """All-selection-based decision"""
        selected_operators = self.EXPLORATION_OPERATORS + self.EXPLOITATION_OPERATORS
        return {
            "strategy": "all",
            "reasoning": f"All select {selected_operators}",
            "selected_operators": selected_operators,
            "confidence": 1.0
        }

    def _random_mode_decision(self):
        """Random mode-based decision"""
        import random
        selected_mode = random.sample(["exploration", "exploitation"], 1)
        if selected_mode[0] == "exploration":
            selected_operators = self.EXPLORATION_OPERATORS
        else:
            selected_operators = self.EXPLOITATION_OPERATORS
        return {
            "strategy": selected_mode[0],
            "reasoning": f"Random select {selected_mode[0]}",
            "selected_operators": selected_operators,
            "confidence": 1.0
        }

    def improve_operator(self, operator_id: str, population: List[Dict]) -> Dict:
        """
        Dynamically improve operator description based on population characteristics and performance history

        Args:
            operator_id: Operator ID (op1-op5)
            population: Current population

        Returns:
            Improvement result dictionary containing:
            - operator: Operator ID
            - improvement_type: "incremental" or "radical"
            - new_description: New operator description
            - reasoning: Improvement reasoning
            - confidence: Confidence score
        """
        if operator_id not in (self.EXPLORATION_OPERATORS + self.EXPLOITATION_OPERATORS):
            logger.warning(f"Unknown operator {operator_id}, returning None")
            return None

        # Analyze population characteristics
        stats = self.analyze_population(population)

        # Build improvement context
        context_dict = self._build_improvement_context(operator_id, stats, population)

        # Call LLM to improve operator
        improvement_result = self._query_llm_for_improvement(operator_id, context_dict)

        if improvement_result is None:
            logger.warning(f"Operator {operator_id} improvement failed")
            return None

        # Update operator description
        self.operator_descriptions[operator_id] = improvement_result["new_description"]

        logger.info(
            f"Operator {operator_id} improvement completed ({improvement_result['improvement_type']}): "
            f"{improvement_result['reasoning']}"
        )

        return {
            "operator": operator_id,
            "improvement_type": improvement_result["improvement_type"],
            "new_description": improvement_result["new_description"],
            "reasoning": improvement_result["reasoning"],
            "confidence": improvement_result["confidence"],
            "population_context": stats
        }

    def _build_improvement_context(self, operator_id: str, stats: Dict, population: List[Dict]) -> Dict[str, str]:
        """Build context for operator improvement"""
        # Collect characteristics of best performing individuals in population
        valid_pop = [ind for ind in population if ind["objective"] is not None]
        valid_pop.sort(key=lambda x: x["objective"])
        top_individuals = valid_pop[:5] if len(valid_pop) >= 5 else valid_pop

        # Build performance history string
        perf_history = self.history["operator_performance"].get(operator_id, [])
        recent_history = perf_history[-10:] if len(perf_history) > 10 else perf_history

        history_lines = []
        for i, perf in enumerate(recent_history):
            gen = perf.get("generation", i)
            mean = perf.get("mean")
            best = perf.get("best")
            success_rate = perf.get("success_rate", 0.0)

            if mean is not None:
                history_lines.append(
                    f"Gen {gen}: Mean={mean:.6f}, Best={best:.6f}, Success Rate={success_rate:.2%}"
                )
            else:
                history_lines.append(
                    f"Gen {gen}: No valid offspring (Success Rate={success_rate:.2%})"
                )

        performance_history = "\n".join(history_lines) if history_lines else "No performance history available"

        # Determine performance status
        if len(recent_history) >= 3:
            recent_means = [p["mean"] for p in recent_history[-3:] if p["mean"] is not None]
            if len(recent_means) >= 2:
                if recent_means[-1] < recent_means[0]:
                    performance_status = "improving performance"
                elif recent_means[-1] > recent_means[0] * 1.05:
                    performance_status = "degrading performance"
                else:
                    performance_status = "stagnating performance"
            else:
                performance_status = "insufficient valid results"
        else:
            performance_status = "insufficient history"

        # Build population context
        pop_context_parts = [
            f"Current Population Size: {stats['size']}",
            f"Best Objective: {stats['best_objective']:.6f}" if stats['best_objective'] is not None else "Best Objective: N/A",
            f"Mean Objective: {stats['mean_objective']:.6f}" if stats['mean_objective'] is not None else "Mean Objective: N/A",
            f"Diversity Score: {stats['diversity']:.4f}",
            f"Convergence Rate: {stats['convergence_rate']:.4f}",
        ]
        population_context = "\n".join(pop_context_parts)

        # Build top algorithms string
        top_algo_parts = []
        for i, ind in enumerate(top_individuals, 1):
            algo_desc = ind.get("algorithm", "No description")
            # Truncate algorithm description to first 150 characters
            algo_summary = algo_desc[:150] + "..." if len(algo_desc) > 150 else algo_desc
            top_algo_parts.append(f"**Algorithm {i}** (Objective: {ind['objective']:.6f})")
            top_algo_parts.append(f"{algo_summary}")
            top_algo_parts.append("")

        top_algorithms = "\n".join(top_algo_parts) if top_algo_parts else "No successful algorithms yet"

        return {
            "performance_history": performance_history,
            "performance_status": performance_status,
            "history_length": len(recent_history),
            "population_context": population_context,
            "top_algorithms": top_algorithms
        }

    def _query_llm_for_improvement(self, operator_id: str, context_dict: Dict[str, str]) -> Dict:
        """Call LLM to improve operator description"""

        current_desc = self.operator_descriptions.get(operator_id, "")
        if not current_desc:
            logger.warning(f"No current description for {operator_id}")
            return None

        user_prompt = file_to_string(str(self.prompt_dir / "user_improve_operator.txt")).format(
            operator_id=operator_id,
            current_description=current_desc,
            performance_status=context_dict["performance_status"],
            history_length=context_dict["history_length"],
            performance_history=context_dict["performance_history"],
            population_context=context_dict["population_context"],
            top_algorithms=context_dict["top_algorithms"]
        )

        if self.llm is None:
            logger.warning("No LLM available for operator improvement")
            return None

        try:
            messages = [
                {"role": "system", "content": self.system_improver},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm._chat_completion_api(messages, temperature=1.0)

            # Extract JSON response
            json_text = _extract_json_block(response)
            improvement_result = json.loads(json_text)

            # Validate response format
            required_fields = ["improvement_type", "reasoning", "new_description", "confidence"]
            if not all(field in improvement_result for field in required_fields):
                logger.warning(f"Invalid improvement response format: {improvement_result}")
                return None

            logger.info(f"Operator {operator_id} improvement: {improvement_result['improvement_type']}")
            logger.info(f"Reasoning: {improvement_result['reasoning']}")
            logger.info(f"New description: {improvement_result['new_description'][:100]}...")

            return improvement_result

        except Exception as e:
            logger.warning(f"Operator improvement failed: {e}")
            return None

    def update_operator_performance(self, operator_id: str, offsprings: List[Dict], generation: int = None):
        """
        Update operator performance statistics

        Args:
            operator_id: Operator ID
            offsprings: List of offspring generated by this operator
            generation: Current generation (optional)
        """
        if operator_id not in self.history["operator_performance"]:
            return

        # Compute performance metrics for this operator
        valid_objs = [off["objective"] for off in offsprings if off["objective"] is not None]

        if valid_objs:
            performance = {
                "generation": generation,
                "mean": float(np.mean(valid_objs)),
                "best": float(np.min(valid_objs)),
                "worst": float(np.max(valid_objs)),
                "std": float(np.std(valid_objs)),
                "success_rate": len(valid_objs) / len(offsprings) if offsprings else 0.0,
                "num_valid": len(valid_objs),
                "num_total": len(offsprings)
            }
        else:
            performance = {
                "generation": generation,
                "mean": None,
                "best": None,
                "worst": None,
                "std": None,
                "success_rate": 0.0,
                "num_valid": 0,
                "num_total": len(offsprings)
            }

        self.history["operator_performance"][operator_id].append(performance)

        logger.info(f"Updated {operator_id} performance: mean={performance['mean']}, "
                    f"best={performance['best']}, success_rate={performance['success_rate']:.2f}")

    def _query_llm_for_operator_check(self, operator_id: str, perf_history: List[Dict], population: List[Dict] = None) -> Dict:
        """
        Call LLM to determine if operator needs improvement

        Args:
            operator_id: Operator ID
            perf_history: Operator performance history
            population: Current population (optional)

        Returns:
            Decision result dictionary containing needs_improvement, reasoning, confidence, improvement_urgency
        """
        current_desc = self.operator_descriptions.get(operator_id, "No description available")

        # Build performance history string
        recent_history = perf_history[-10:] if len(perf_history) > 10 else perf_history
        history_lines = []
        for i, perf in enumerate(recent_history):
            gen = perf.get("generation", i)
            mean = perf.get("mean")
            best = perf.get("best")
            success_rate = perf.get("success_rate", 0.0)

            if mean is not None:
                history_lines.append(
                    f"Gen {gen}: Mean={mean:.6f}, Best={best:.6f}, Success Rate={success_rate:.2%}"
                )
            else:
                history_lines.append(
                    f"Gen {gen}: No valid offspring (Success Rate={success_rate:.2%})"
                )

        performance_history = "\n".join(history_lines) if history_lines else "No performance history available"

        # Determine performance status
        if len(recent_history) >= 3:
            recent_means = [p["mean"] for p in recent_history[-3:] if p["mean"] is not None]
            if len(recent_means) >= 2:
                if recent_means[-1] < recent_means[0]:
                    performance_status = "improving performance"
                elif recent_means[-1] > recent_means[0] * 1.05:
                    performance_status = "degrading performance"
                else:
                    performance_status = "stagnating performance"
            else:
                performance_status = "insufficient valid results"
        else:
            performance_status = "insufficient history"

        # Build population context
        if population is not None:
            stats = self.analyze_population(population)
            pop_context_parts = [
                f"Current Population Size: {stats['size']}",
                f"Best Objective: {stats['best_objective']:.6f}" if stats['best_objective'] is not None else "Best Objective: N/A",
                f"Mean Objective: {stats['mean_objective']:.6f}" if stats['mean_objective'] is not None else "Mean Objective: N/A",
                f"Diversity Score: {stats['diversity']:.4f}",
                f"Convergence Rate: {stats['convergence_rate']:.4f}",
            ]
            population_context = "\n".join(pop_context_parts)
        else:
            population_context = "Population context not available"

        # Build user prompt
        user_prompt = file_to_string(str(self.prompt_dir / "user_check_operator.txt")).format(
            operator_id=operator_id,
            current_description=current_desc,
            performance_history=performance_history,
            performance_status=performance_status,
            history_length=len(recent_history),
            population_context=population_context
        )

        if self.llm is None:
            logger.warning("No LLM available for operator evaluation")
            return None

        try:
            messages = [
                {"role": "system", "content": self.system_evaluator},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm._chat_completion_api(messages, temperature=1.0)

            # Extract JSON response
            json_text = _extract_json_block(response)
            decision = json.loads(json_text)
        
            # Validate response format
            required_fields = ["needs_improvement", "reasoning", "confidence", "improvement_urgency"]
            if not all(field in decision for field in required_fields):
                logger.warning(f"Invalid evaluation response format: {decision}")
                return None

            return decision

        except Exception as e:
            logger.warning(f"Operator evaluation failed: {e}")
            return None

    def check_operator_needs_improvement(self, operator_id: str, population: List[Dict] = None, 
                                        use_heuristic: bool = False, no_improvement_threshold: int = 5) -> Tuple[bool, str]:
        """
        Check if operator needs improvement

        Args:
            operator_id: Operator ID
            population: Current population (optional, for providing context)
            use_heuristic: Whether to use heuristic rules for judgment (based on historical performance, without calling LLM)
            no_improvement_threshold: Threshold for heuristic rules, number of consecutive rounds without improvement to trigger improvement (default 5)

        Returns:
            (needs_improvement, reason): Whether improvement is needed and the reason
        """
        if operator_id not in self.history["operator_performance"]:
            return False, "No performance history available"

        perf_history = self.history["operator_performance"][operator_id]

        # Need at least 3 records to make judgment
        if len(perf_history) < 3:
            return False, "Insufficient performance history (need at least 3 generations)"

        # If using heuristic rules, judge directly based on historical performance
        if use_heuristic:
            return self._heuristic_check_improvement(operator_id, perf_history, no_improvement_threshold)

        # Call LLM for decision
        decision = self._query_llm_for_operator_check(operator_id, perf_history, population)

        if decision is None:
            # LLM decision failed, return False
            logger.warning(f"LLM decision failed, operator {operator_id} will not be improved for now")
            return False, "LLM evaluation failed"

        needs_improvement = decision.get("needs_improvement", False)
        reasoning = decision.get("reasoning", "")
        confidence = decision.get("confidence", 0.0)
        urgency = decision.get("improvement_urgency", "low")

        if needs_improvement:
            logger.info(f"LLM determined operator {operator_id} needs improvement (confidence: {confidence:.2f}, urgency: {urgency})")
            logger.info(f"Reason: {reasoning}")
            return True, reasoning
        else:
            logger.info(f"LLM determined operator {operator_id} does not need improvement for now (confidence: {confidence:.2f})")
            return False, reasoning

    def _heuristic_check_improvement(self, operator_id: str, perf_history: List[Dict], 
                                     threshold: int = 5) -> Tuple[bool, str]:
        """
        Check if operator needs improvement based on heuristic rules
        Rule: If the operator's average objective value does not improve (decrease) for threshold consecutive times, it needs improvement

        Args:
            operator_id: Operator ID
            perf_history: Performance history records
            threshold: Threshold for consecutive rounds without improvement

        Returns:
            (needs_improvement, reason): Whether improvement is needed and the reason
        """
        # Need at least threshold records
        if len(perf_history) < threshold:
            return False, f"Insufficient history for heuristic check (need at least {threshold} generations)"

        # Extract the average objective values from the most recent threshold records
        recent_means = []
        for perf in perf_history[-threshold:]:
            mean_val = perf.get("mean")
            if mean_val is not None:
                recent_means.append(mean_val)
            else:
                # If there are invalid records, also consider as no improvement
                recent_means.append(float('inf'))

        # Check for consecutive no improvement
        # Smaller objective values are better, so "improvement" means the next value is smaller than the previous one
        no_improvement_count = 0
        for i in range(1, len(recent_means)):
            if recent_means[i] >= recent_means[i-1]:
                no_improvement_count += 1
            else:
                # Has improvement, reset counter
                no_improvement_count = 0

        # If there's no improvement for threshold-1 consecutive times (i.e., from 1st to threshold-th, no improvement)
        needs_improvement = (no_improvement_count >= threshold - 1)

        if needs_improvement:
            reason = (
                f"Operator {operator_id}'s average objective value did not improve for {threshold} consecutive times "
                f"(Most recent {threshold} times: {[f'{m:.6f}' if m != float('inf') else 'N/A' for m in recent_means]})"
            )
            logger.info(f"Heuristic rule judgment: {reason}")
            return True, reason
        else:
            reason = f"Operator {operator_id} performance is normal, with recent improvements"
            logger.info(f"Heuristic rule judgment: {reason}")
            return False, reason

    def get_summary(self) -> Dict:
        """Get execution summary of planner agent"""
        return {
            "total_decisions": len(self.history["decisions"]),
            "strategy_distribution": self._count_strategies(),
            "operator_usage": self._count_operator_usage(),
            "population_trend": self._get_population_trend()
        }

    def _count_strategies(self) -> Dict[str, int]:
        """Count usage of each strategy"""
        counts = {"exploration": 0, "exploitation": 0}
        for decision in self.history["decisions"]:
            strategy = decision["decision"].get("strategy")
            counts[strategy] = counts.get(strategy, 0) + 1
        return counts

    def _count_operator_usage(self) -> Dict[str, int]:
        """Count usage of each operator"""
        counts = {}
        for decision in self.history["decisions"]:
            for op in decision["decision"].get("selected_operators", []):
                counts[op] = counts.get(op, 0) + 1
        return counts

    def _get_population_trend(self) -> Dict:
        """Get population evolution trend"""
        if not self.history["population_stats"]:
            return {}
        
        stats = self.history["population_stats"]
        return {
            "initial_best": stats[0]["best_objective"],
            "final_best": stats[-1]["best_objective"],
            "improvement": (
                stats[0]["best_objective"] - stats[-1]["best_objective"]
                if stats[0]["best_objective"] is not None and stats[-1]["best_objective"] is not None
                else None
            ),
            "diversity_trend": [s["diversity"] for s in stats[-5:]]  # Most recent 5 generations
        }
