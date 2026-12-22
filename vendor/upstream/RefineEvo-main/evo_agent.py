"""
Agent integrating experience pool + evolutionary algorithm + planner
"""

from __future__ import annotations
import json
import logging
import os
import time
from pathlib import Path
import numpy as np

from utils.utils import save_json
from evo_interface import EvolutionInterface


logger = logging.getLogger(__name__)


class EvoAgent:

    def __init__(self, cfg, root_dir,
                 generator_llm=None, exp_pool=None, planner=None):
        """
        Initialize evolution agent

        Args:
            cfg: Configuration object
            root_dir: Root directory
            generator_llm: Generator LLM
            exp_pool: Experience pool
            planner: Planner agent (newly added)
        """
        self.cfg = cfg
        self.root_dir = Path(root_dir).resolve()
        
        # Save LLM reference for subsequent token usage statistics
        self.generator_llm = generator_llm
        self.exp_pool = exp_pool

        self.evo = EvolutionInterface(
            pool=exp_pool,
            init_pop_size = cfg.init_pop_size,
            pop_size = cfg.pop_size,
            llm_interface = generator_llm,
            problem_cfg = cfg.problem,
            selection_method = "prob_rank",
            management_method = "pop_greedy",
            n_proc = 10,
            timeout = cfg.timeout,
            project_root=Path(root_dir).resolve()
        )
        self.pop_size = cfg.pop_size
        self.n_pop = cfg.n_pop

        self.runtime_paths = cfg.paths
        self.iter_root = self.runtime_paths.iter_dir
        self.best_dir = self.runtime_paths.best_dir

        # Pass operator descriptions to planner
        if planner is not None:
            planner.operator_descriptions = self.evo.operators.op_desc_dict.copy()
            logging.info("Operator descriptions passed to planner")
        self.planner = planner  # Newly added: planner agent

        # Newly added: strategy decision history
        self.strategy_history = []
        # Newly added: operator improvement history
        self.improvement_history = []

        self.generation = 0
        self.init_problem()

    def init_problem(self):
        """Load problem prompts"""
        problem_cfg = self.cfg.problem
        self.problem = problem_cfg.problem_name
        self.problem_desc = problem_cfg.description
        self.problem_size = problem_cfg.problem_size
        self.func_name = problem_cfg.func_name
        self.obj_type = problem_cfg.obj_type
        self.problem_type = problem_cfg.problem_type

        logging.info("Task name: %s", self.problem)
        logging.info("Problem description: %s", self.problem_desc)
        logging.info("Objective function: %s", self.func_name)

    def get_token_usage_summary(self):
        """
        Get summary of token usage for all LLMs
        
        Returns:
            dict: Dictionary containing token usage for each LLM and total
        """
        summary = {
            "generator_llm": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": 0},
            "reflector_llm": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": 0},
            "planner_llm": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": 0},
            "total": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "call_count": 0}
        }
        
        # Get token usage from generator_llm
        if self.generator_llm is not None and hasattr(self.generator_llm, 'get_token_usage'):
            usage = self.generator_llm.get_token_usage()
            summary["generator_llm"] = usage
            for key in ["prompt_tokens", "completion_tokens", "total_tokens", "call_count"]:
                summary["total"][key] += usage.get(key, 0)
        
        # Get token usage from reflector_llm (through experience pool)
        if self.exp_pool is not None and hasattr(self.exp_pool, 'llm'):
            reflector_llm = self.exp_pool.llm
            if reflector_llm is not None and hasattr(reflector_llm, 'get_token_usage'):
                usage = reflector_llm.get_token_usage()
                summary["reflector_llm"] = usage
                for key in ["prompt_tokens", "completion_tokens", "total_tokens", "call_count"]:
                    summary["total"][key] += usage.get(key, 0)
        
        # Get token usage from planner_llm
        if self.planner is not None and hasattr(self.planner, 'llm'):
            planner_llm = self.planner.llm
            if planner_llm is not None and hasattr(planner_llm, 'get_token_usage'):
                usage = planner_llm.get_token_usage()
                summary["planner_llm"] = usage
                for key in ["prompt_tokens", "completion_tokens", "total_tokens", "call_count"]:
                    summary["total"][key] += usage.get(key, 0)
        
        return summary
    
    def get_evaluation_stats(self):
        """
        Get heuristic evaluation count statistics
        
        Returns:
            dict: Dictionary containing evaluation count statistics
        """
        return self.evo.get_evaluation_stats()
    
    def get_tokens_vs_evals_curve(self):
        """
        Get curve data of tokens vs evaluation count
        
        Returns:
            list: List of data points, each containing eval_count and cumulative_tokens
        """
        return self.evo.get_tokens_vs_evals_curve()

    def _compute_token_delta(self, prev_usage, curr_usage):
        """
        Compute the increment between two token usage statistics
        
        Args:
            prev_usage: Previous token usage statistics
            curr_usage: Current token usage statistics
            
        Returns:
            dict: Token usage increment
        """
        delta = {}
        for llm_name in ["generator_llm", "reflector_llm", "planner_llm", "total"]:
            delta[llm_name] = {}
            for key in ["prompt_tokens", "completion_tokens", "total_tokens", "call_count"]:
                prev_val = prev_usage.get(llm_name, {}).get(key, 0)
                curr_val = curr_usage.get(llm_name, {}).get(key, 0)
                delta[llm_name][key] = curr_val - prev_val
        return delta

    def _log_token_usage(self, generation, delta, cumulative):
        """
        Output token usage logs
        
        Args:
            generation: Current generation number
            delta: Token usage increment for this round
            cumulative: Cumulative token usage
        """
        # Get evaluation statistics
        eval_stats = self.get_evaluation_stats()
        
        logging.info(f"=== Generation {generation} Token Usage ===")
        logging.info(f"  Current Round:")
        logging.info(f"    Generator: input={delta['generator_llm']['prompt_tokens']}, "
                     f"output={delta['generator_llm']['completion_tokens']}, "
                     f"total={delta['generator_llm']['total_tokens']}, "
                     f"calls={delta['generator_llm']['call_count']}")
        logging.info(f"    Reflector: input={delta['reflector_llm']['prompt_tokens']}, "
                     f"output={delta['reflector_llm']['completion_tokens']}, "
                     f"total={delta['reflector_llm']['total_tokens']}, "
                     f"calls={delta['reflector_llm']['call_count']}")
        logging.info(f"    Planner:   input={delta['planner_llm']['prompt_tokens']}, "
                     f"output={delta['planner_llm']['completion_tokens']}, "
                     f"total={delta['planner_llm']['total_tokens']}, "
                     f"calls={delta['planner_llm']['call_count']}")
        logging.info(f"    Total:     input={delta['total']['prompt_tokens']}, "
                     f"output={delta['total']['completion_tokens']}, "
                     f"total={delta['total']['total_tokens']}, "
                     f"calls={delta['total']['call_count']}")
        logging.info(f"  Cumulative Usage:")
        logging.info(f"    Total Input Tokens: {cumulative['total']['prompt_tokens']}")
        logging.info(f"    Total Output Tokens: {cumulative['total']['completion_tokens']}")
        logging.info(f"    Total Tokens: {cumulative['total']['total_tokens']}")
        logging.info(f"    Total Calls: {cumulative['total']['call_count']}")
        logging.info(f"  Heuristic Evaluation Statistics:")
        logging.info(f"    Total Evaluations: {eval_stats['total_evaluations']}")
        logging.info(f"    Successful Evaluations: {eval_stats['successful_evaluations']}")
        logging.info(f"    Failed Evaluations: {eval_stats['failed_evaluations']}")
        logging.info(f"    Timeout Evaluations: {eval_stats['timeout_evaluations']}")

    # ------------------------------------------------------------------ #
    # Main Loop
    # ------------------------------------------------------------------ #
    def evolve(self):
        time_start = time.time()
        
        # Record token usage before initialization
        token_usage_init_before = self.get_token_usage_summary()
        
        # Create initial population
        logging.info("Creating initial population...")
        population = self.evo.population_init()
        # Population management
        population = self.evo.manage(population, self.pop_size)
        logging.info("Initial population:")
        for ind in population:
            logging.info(f"  Individual {ind['id']['uid']}: Obj={ind['objective']}")
        self.evo.save_population(population, self.generation, self.iter_root)
        
        # Output token usage for initialization phase
        token_usage_init_after = self.get_token_usage_summary()
        token_delta_init = self._compute_token_delta(token_usage_init_before, token_usage_init_after)
        logging.info("=== Initialization Phase Token Usage ===")
        logging.info(f"  Generator: input={token_delta_init['generator_llm']['prompt_tokens']}, "
                     f"output={token_delta_init['generator_llm']['completion_tokens']}, "
                     f"total={token_delta_init['generator_llm']['total_tokens']}, "
                     f"calls={token_delta_init['generator_llm']['call_count']}")

        # Iterative evolution
        for pop_id in range(self.n_pop):
            
            # Record token usage at the start of this round
            token_usage_before = self.get_token_usage_summary()

            # ===== Use planner to decide strategy and select operators =====
            if self.planner is not None:
                # Call planner to decide exploration/exploitation strategy
                decision = self.planner.decide_strategy(
                    population=population,
                    generation=self.generation,
                    strategy="llm"
                )
                
                # Get selected operators
                selected_operators = decision.get("selected_operators")
                strategy = decision.get("strategy")
                reason = decision.get("reasoning")
                
                # Record decision
                self.strategy_history.append({
                    "generation": self.generation,
                    "strategy": strategy,
                    "operators": selected_operators,
                    "reasoning": reason
                })
                
                logging.info(f"=== Generation {self.generation+1} Strategy Decision ===")
                logging.info(f"Strategy: {strategy}")
                logging.info(f"Selected operators: {selected_operators}")
                logging.info(f"Decision reasoning: {reason}")

                # Dynamically improve operators (based on LLM decision)
                for op in selected_operators:
                    #needs_improvement = False
                    needs_improvement, stagnation_reason = self.planner.check_operator_needs_improvement(op, population)
                    
                    # if (pop_id+1) % 2 == 0:
                    #     needs_improvement = True
                    #     stagnation_reason = "2 generations"
                    
                    if needs_improvement:
                        logging.info(f"--- Generation {self.generation}: Detected operator {op} needs improvement ---")
                        logging.info(f"Reason: {stagnation_reason}")

                        improvement = self.planner.improve_operator(op, population)

                        if improvement:
                            improvement_type = improvement.get("improvement_type", "unknown")
                            new_description = improvement.get("new_description")
                            reasoning = improvement.get("reasoning", "")
                            confidence = improvement.get("confidence", 0.0)

                            if new_description:
                                # Synchronize operator description update to evo.operators
                                self.evo.operators.op_desc_dict[op] = new_description

                                # Record improvement history
                                self.improvement_history.append({
                                    "generation": self.generation,
                                    "operator_id": op,
                                    "improvement_type": improvement_type,
                                    "reasoning": reasoning,
                                    "confidence": confidence,
                                    "new_description": new_description
                                })

                                logging.info(f"Operator {op} improved:")
                                logging.info(f"  Improvement type: {improvement_type}")
                                logging.info(f"  Confidence: {confidence:.2f}")
                                logging.info(f"  Improvement reason: {reasoning}")
                                logging.info(f"  New description: {new_description}")
                            else:
                                logging.warning(f"Operator {op} improvement failed: No new description obtained")
            else:
                # If no planner, randomly select 3 operators
                import random
                # selected_operators = random.sample(["op1","op2","op3","op4","op5"], 5)
                selected_operators = ["op4","op5","op3","op2","op1"]
                logging.info(f"No planner used, randomly selected 3 operators: {selected_operators}")

            # Statistics for each generation
            offsprings_gen = []
            dup_obj_skips_gen = 0
            gen_all_objs = []
            self.generation += 1
            
            # ===== Apply operators sequentially (using selected operators) =====
            for op in selected_operators:
                
                parents, offsprings = self.evo.get_algorithm(population, op)
                
                # Update planner's operator performance statistics
                if self.planner is not None:
                    self.planner.update_operator_performance(op, offsprings, generation=self.generation)
                
                # Operator-level statistics (r1, l, mean, variance)
                objs_op_valid, stas_dict = self.evo.compute_off_stas(op, offsprings, self.generation, self.iter_root)
                
                # Accumulate to generation summary
                offsprings_gen.extend(offsprings)
                gen_all_objs.extend(objs_op_valid)

                # Summary for each operator
                logging.info(
                    f"  Operator {op} generated {len(offsprings)} individuals, "
                    f"r1={stas_dict['r1']}, l={stas_dict['l']}, "
                    f"mean={stas_dict['mean']}, var={stas_dict['var']}"
                )

            # Fitness statistics and save for all new individuals in this generation
            mean_gen = float(np.mean(gen_all_objs)) if len(gen_all_objs) > 0 else None
            var_gen = float(np.var(gen_all_objs)) if len(gen_all_objs) > 0 else None
            save_json(
                {
                    "generation": self.generation,
                    "objectives": gen_all_objs,
                    "mean": mean_gen,
                    "var": var_gen,
                },
                os.path.join(self.iter_root, "stats", f"stats_gen_{self.generation}.json")
            )

            # Population management
            population, dup_obj_skips_gen = self.evo.add2pop(population, offsprings_gen)
            size_act = min(len(population)+len(offsprings_gen), self.pop_size)
            population = self.evo.manage(population, size_act)
            # Save population for current generation
            self.evo.save_population(population, self.generation, self.iter_root)
            
            # Generation summary output
            logging.info(
                f"Generation {self.generation} summary: Added {len(offsprings_gen)} individuals, "
                f"skipped {dup_obj_skips_gen} due to duplicate objectives. "
                f"New individuals fitness statistics: mean={mean_gen}, var={var_gen}"
            )

            # Save best individual
            best_individual = self.evo.get_best_individual(population)
            self.evo.save_best_individual(best_individual, self.generation, self.best_dir)
            
            # Statistics
            stats = self.evo.get_statistics(population)
            elapsed_time = (time.time() - time_start) / 60
            
            # Save population information
            save_json(stas_dict, os.path.join(self.iter_root, "stats", f"stats_pop_{self.generation}.json"))

            logging.info(f"--- Generation {self.generation}/{self.n_pop} completed")
            logging.info(f"--- Time elapsed: {elapsed_time:.1f} minutes")
            logging.info(f"--- Population statistics:")
            logging.info(f"    Best: {stats['best']:.6f}")
            logging.info(f"    Mean: {stats['mean']:.6f}")
            logging.info(f"    Std: {stats['std']:.6f}")
            
            # Compute and output token usage for this round
            token_usage_after = self.get_token_usage_summary()
            token_delta = self._compute_token_delta(token_usage_before, token_usage_after)
            self._log_token_usage(self.generation, token_delta, token_usage_after)

        # ===== Save planner summary =====
        if self.planner is not None:
            planner_summary = self.planner.get_summary()
            save_json(
                planner_summary,
                os.path.join(self.runtime_paths.run_dir, "planner_summary.json")
            )
            logging.info("Planner summary saved")
            
            # Save strategy decision history
            save_json(
                self.strategy_history,
                os.path.join(self.runtime_paths.run_dir, "strategy_history.json")
            )
            logging.info("Strategy decision history saved")

            # Save operator improvement history
            save_json(
                self.improvement_history,
                os.path.join(self.runtime_paths.run_dir, "improvement_history.json")
            )
            logging.info("Operator improvement history saved")

        # ===== Save token usage statistics and evaluation statistics =====
        token_usage_summary = self.get_token_usage_summary()
        eval_stats = self.get_evaluation_stats()
        curve_data = self.get_tokens_vs_evals_curve()
        
        # Merge evaluation statistics and curve data into token_usage_summary
        token_usage_summary["evaluation_stats"] = eval_stats
        token_usage_summary["tokens_vs_evals_curve"] = curve_data
        
        save_json(
            token_usage_summary,
            os.path.join(self.runtime_paths.run_dir, "token_usage.json")
        )
        logging.info("Token usage and evaluation statistics saved")
        logging.info(f"Token usage statistics: prompt={token_usage_summary['total']['prompt_tokens']}, "
                     f"completion={token_usage_summary['total']['completion_tokens']}, "
                     f"total={token_usage_summary['total']['total_tokens']}")
        logging.info(f"Heuristic evaluation statistics: total={eval_stats['total_evaluations']}, "
                     f"successful={eval_stats['successful_evaluations']}, "
                     f"failed={eval_stats['failed_evaluations']}, "
                     f"timeout={eval_stats['timeout_evaluations']}")
        logging.info(f"Curve data points: {len(curve_data)}")

        return {
            "code": best_individual["code"],
            "objective": best_individual["objective"]
        }
