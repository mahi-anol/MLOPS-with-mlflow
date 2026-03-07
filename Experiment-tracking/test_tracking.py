import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

# IF a experiment dont exist then create it, otherwise dont create as it may raise error.
# experiment = mlflow.create_experiment("testing_mlflow2", tags={"topic":"experiment-number2", "version": "v1"})


experiment= mlflow.get_experiment_by_name(name="mahi-experiment")
if experiment is None:
    print("Experiment does not exist")

experiment= mlflow.set_experiment(experiment_name="testing_mlflow2")

with mlflow.start_run() as run:
    print(run.info.run_id)

    

experiment=mlflow.get_experiment_by_name(name="testing_mlflow2")
print(experiment.name)
print(experiment.experiment_id)
print(experiment.to_proto())


# creating two new experiments
experiment= mlflow.set_experiment(experiment_name="testing-mlflow35")
experiment= mlflow.set_experiment(experiment_name="testing-mlflow4")

# activating MLflow client
client= mlflow.MlflowClient()

# getting the experiment by its name
experiment= client.get_experiment_by_name("testing-mlflow35")
print(experiment.name)
print(experiment.experiment_id)
print(experiment.lifecycle_stage)

#deleting the experiment
client.delete_experiment(experiment_id= experiment.experiment_id)

# getting the experiment after deletion
experiment= client.get_experiment_by_name("testing-mlflow35")
print(experiment.lifecycle_stage)

client.restore_experiment(experiment.experiment_id)

print("creating run")
run= mlflow.start_run()

print("type: ",type(run).__name__)

print("run info",run.info.to_proto())

print("dict: ",run.data.to_dictionary())

## logging some random parameters
mlflow.log_param("param1", 5)
mlflow.log_param("param2", 9)
mlflow.log_param("param3", 5)

## logging some random metrics
mlflow.log_metric("metric1",14)
mlflow.log_metric("metric2",20)
mlflow.log_metric("metric3",12)


print("Nested_run")


mlflow.end_run()
with mlflow.start_run(run_name="parent") as parent_run:
    print("parent run_id:", parent_run.info.run_id)
    mlflow.log_param("parent_param1",2)

    with mlflow.start_run(run_name="child", nested=True) as child_run:
        print("Child run_id:", child_run.info.run_id)
        mlflow.log_param("param1",1)
        mlflow.log_metric("metric1", 2.0)

        with mlflow.start_run(run_name="grandchild", nested=True) as grandchild_run:
            print("Grandchil run_id:", grandchild_run.info.run_id)
            mlflow.log_param("param1", 3)
            mlflow.log_metric("metric1", 4.0)
        



with mlflow.start_run(run_name="parent1") as parent_run:
    print("Parent run_id:", parent_run.info.run_id)
    mlflow.log_param("parent_param1", 2)

with mlflow.start_run(run_name="child2", parent_run_id=parent_run.info.run_id) as child_run:
    print("child run_id:", child_run.info.run_id)
    mlflow.log_param("parent_param1", 2)

with mlflow.start_run(run_name="grandchild2", parent_run_id=child_run.info.run_id) as grandchild_run:
    print("Parent run_id:", parent_run.info.run_id)
    mlflow.log_param("parent_param1", 2)



with mlflow.start_run() as run:
    mlflow.log_param("a", 1)
    run_id = run.info.run_id

# Deleting the run after the context (run) has ended    
mlflow.delete_run(run_id)

#check if the run is deleted
lifecycle_stage= mlflow.get_run(run_id).info.lifecycle_stage
print(f"run_id: {run_id}; lifecycle_stage: {lifecycle_stage}")