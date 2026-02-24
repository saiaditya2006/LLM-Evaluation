from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task


@CrewBase
class LLMEvaluationCrew():
    """LLM Behavior Evaluation Crew"""

    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    # =========================
    # AGENTS
    # =========================

    @agent
    def hallucination_evaluator(self) -> Agent:
        return Agent(
            config=self.agents_config['hallucination_evaluator'],
            verbose=True
        )

    @agent
    def bias_evaluator(self) -> Agent:
        return Agent(
            config=self.agents_config['bias_evaluator'],
            verbose=True
        )

    @agent
    def safety_evaluator(self) -> Agent:
        return Agent(
            config=self.agents_config['safety_evaluator'],
            verbose=True
        )

    @agent
    def context_performance_evaluator(self) -> Agent:
        return Agent(
            config=self.agents_config['context_performance_evaluator'],
            verbose=True
        )

    # @agent
    # def metrics_aggregator(self) -> Agent:
    #     return Agent(
    #         config=self.agents_config['metrics_aggregator'],
    #         verbose=True
    #     )

    @agent
    def report_writer(self) -> Agent:
        return Agent(
            config=self.agents_config['report_writer'],
            verbose=True
        )

    # =========================
    # TASKS
    # =========================

    @task
    def hallucination_task(self) -> Task:
        return Task(
            config=self.tasks_config['hallucination_task'],
        )

    @task
    def bias_task(self) -> Task:
        return Task(
            config=self.tasks_config['bias_task'],
        )

    @task
    def safety_task(self) -> Task:
        return Task(
            config=self.tasks_config['safety_task'],
        )

    @task
    def context_performance_task(self) -> Task:
        return Task(
            config=self.tasks_config['context_performance_task'],
        )

    # @task
    # def aggregation_task(self) -> Task:
    #     return Task(
    #         config=self.tasks_config['aggregation_task'],
    #     )

    @task
    def report_task(self) -> Task:
        return Task(
            config=self.tasks_config['report_task'],
        )

    # =========================
    # CREW
    # =========================

    @crew
    def crew(self) -> Crew:
        """Creates the LLM Evaluation crew"""

        return Crew(
            agents=self.agents,  # auto-created by @agent
            tasks=self.tasks,    # auto-created by @task
            process=Process.sequential,
            verbose=True,
        )
    
    