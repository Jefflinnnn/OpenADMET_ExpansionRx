import marimo

__generated_with = "0.18.1"
app = marimo.App()


@app.cell
def _():
    import pandas as pd
    import numpy as np
    import altair as alt
    return alt, np, pd


@app.cell
def _(pd):
    # Load data
    training_df = pd.read_csv("hf://datasets/openadmet/openadmet-expansionrx-challenge-train-data/expansion_data_train.csv")
    testing_df = pd.read_csv("hf://datasets/openadmet/openadmet-expansionrx-challenge-test-data-blinded/expansion_data_test_blinded.csv")

    # Endpoints 
    assay_endpoints = list(training_df.columns)[2:]
    return assay_endpoints, training_df


@app.cell
def _(training_df):
    # Notes: 
    # 9 endpoints
    # LogD, KSOL, HLM CLint, MLM Clint, Caco-2 Permeability Papp A>B, Caco-2 Permeability Efflux, MPPB, MBPB, MGMB

    # Only gLogD is in log scale -- 
    # TODO: Log all other columns 

    # Task is prospective as molecule number represents relative time of synthesis; Full test set training might provide over-optimism during test.
    # Molecule name already sorted temporally
    # TODO: First 80% of molecules as Training then last 20% of molecules as Validation

    # Endpoints individually judged on MAE 
    # Normalize based on Assay dynamic range or z-normalize?
    # TODO: L1 Loss for model
    # TODO: Normalize before calculating loss

    # 
    training_df
    return


@app.cell
def _(alt, np, pd):
    # Example utils 
    def apply_log_transform(df: pd.DataFrame, columns: list, epsilon = 10e-6) -> pd.DataFrame:
        for column in columns: 
            # Epsilon to handle 0 values 
            # Np automatically handles NaNs
            df[column] = np.log10(df[column] + epsilon)
        return df 

    def z_scaler(df: pd.DataFrame, columns: list) -> dict:
        scaler_params = {}
        for column in columns: 
            mean = np.nanmean(df[column])
            std = np.nanstd(df[column])
            scaler_params[column] = {'mean': mean, 'std': std}
        return scaler_params

    def apply_z_normalization(df: pd.DataFrame, scaler_params, columns: list) -> pd.DataFrame: 
        for column in scaler_params.keys():
            mean = scaler_params[column]['mean']
            std = scaler_params[column]['std']

            df[column] = (df[column] - mean) / std
        return df

    def visualize_endpoint_distributions(df: pd.DataFrame, assay_endpoints: list):
        charts = []
        for endpoint in assay_endpoints:
            bar = alt.Chart(df).mark_bar().encode(
                x = alt.X(endpoint, bin=alt.Bin(maxbins=50), title = endpoint),
                y = alt.Y('count()', title = 'Frequency')
            ).properties(
                title = endpoint
            )
            charts.append(bar)

        row_list = []
        for i in range(0, len(charts), 3):
            row_charts = charts[i:i + 3]
            hconcat_row = alt.hconcat(*row_charts)
            row_list.append(hconcat_row)
    
        combined_chart = alt.vconcat(*row_list).configure_axis(grid = False)
        return combined_chart

    def simple_data_splitter(df: pd.DataFrame, split_percentage = 0.8) -> list[pd.DataFrame, pd.DataFrame]:
        # We can do this because the data (molecule E-XXXXXX)is ordered.
        total_rows = len(df)
        split_index = int(total_rows * split_percentage)
        train_split = df[:split_index]
        val_split = df[split_index:] 
        return [train_split, val_split]




    # Example workflow:
    # endpoints_to_be_logged = list(training_df.columns)[3:]
    # endpoints_to_be_normalized = list(training_df.columns)[2:]

    # log_transform_training_df = apply_log_transform(training_df, endpoints_to_be_logged)
    # scaler_params = z_scaler(log_transform_training_df, endpoints_to_be_normalized)
    # scaled_training_df = apply_z_normalization(scaled_training_df, scaler_params, endpoints_to_be_normalized)
    # scaled_validation_df = apply_z_normalization(scaled_training_df, scaler_params, endpoints_to_be_normalized)
    return simple_data_splitter, visualize_endpoint_distributions


@app.cell
def _(assay_endpoints, training_df, visualize_endpoint_distributions):
    # Visualizing data distribution (Trying out Altair)
    visualize_endpoint_distributions(training_df, assay_endpoints)
    return


@app.cell
def _(alt, pd, training_df):
    # Missing Values 
    missing_cols = pd.DataFrame(
        round((training_df.isna().sum().sort_values()/len(training_df)) * 100, 2).reset_index()).rename(columns = {'index': 'Assay', 0:'% Missing'})

    alt.Chart(missing_cols).mark_bar().encode(
        x = alt.X('Assay', sort = 'ascending'),
        y = alt.Y('% Missing')
    )
    return


@app.cell
def _(training_df):
    training_df.describe()
    return


@app.cell
def _(simple_data_splitter, training_df):
    train, val = simple_data_splitter(training_df)
    return


@app.cell
def _():
    # import random

    # import wandb

    # # Start a new wandb run to track this script.
    # run = wandb.init(
    #     # Set the wandb entity where your project will be logged (generally your team name).
    #     entity="jefflinnnn-personal",
    #     # Set the wandb project where this run will be logged.
    #     project="test",
    #     # Track hyperparameters and run metadata.
    #     config={
    #         "learning_rate": 0.02,
    #         "architecture": "CNN",
    #         "dataset": "CIFAR-100",
    #         "epochs": 10,
    #     },
    # )

    # # Simulate training.
    # epochs = 10
    # offset = random.random() / 5
    # for epoch in range(2, epochs):
    #     acc = 1 - 2**-epoch - random.random() / epoch - offset
    #     loss = 2**-epoch + random.random() / epoch + offset

    #     # Log metrics to wandb.
    #     run.log({"acc": acc, "loss": loss})

    # # Finish the run and upload any remaining data.
    # run.finish()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
