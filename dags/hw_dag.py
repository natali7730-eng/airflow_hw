import datetime as dt
import sys
from modules.predict import predict

sys.path.append("/opt/airflow/dags")

from airflow.models import DAG
from airflow.providers.standard.operators.python import PythonOperator
from modules.pipeline import pipeline


default_args = {
    "owner": "airflow",
    "start_date": dt.datetime(2022, 6, 10),
    "retries": 1,
    "retry_delay": dt.timedelta(minutes=1),
    "depends_on_past": False,
}


with DAG(
    dag_id="car_price_pipeline",
    default_args=default_args,
    schedule=None,
    catchup=False,
) as dag:

    pipeline_task = PythonOperator(
        task_id="pipeline",
        python_callable=pipeline,
    )