import pandas as pd

def load_data(per_game_path, advanced_path):
    """
    Load per game and advanced statistics data from CSV files.

    Args:
        per_game_path (str): Path to the per game statistics CSV file.
        advanced_path (str): Path to the advanced statistics CSV file.

    Returns:
        tuple: A tuple containing two DataFrames, one for per game stats and one for advanced stats.
    """
    per_game_df = pd.read_csv(per_game_path)
    advanced_df = pd.read_csv(advanced_path)
    
    return per_game_df, advanced_df

def save_processed_data(df, output_path):
    """
    Save the processed DataFrame to a CSV file.

    Args:
        df (pd.DataFrame): The DataFrame to save.
        output_path (str): The path where the DataFrame will be saved.
    """
    df.to_csv(output_path, index=False)