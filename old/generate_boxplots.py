import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def generate_boxplots(df):
    # Map items to their respective psychometric subscales
    subscale_mapping = {
        'FW': [0, 1, 2, 3, 4],
        'DE': [5, 6, 7, 8, 9],
        'DU': [10, 11, 12, 13, 14]
    }

    sns.set_theme(style="whitegrid")

    for scale_name, item_indices in subscale_mapping.items(): # iterate through subscales and generate isolated plots
        subset = df[df['item'].isin(item_indices)]            # Data isolation for the current subscale

        # Render architecture
        plt.figure(figsize=(14, 7))
        sns.boxplot(
            data=subset, 
            x='lang', 
            y='score', 
            hue='model',
            palette="Set2"
        )
        
        # UI components and layout constraints
        plt.title(f'Score Distribution across Languages and Models: {scale_name} Subscale', fontsize=14)
        plt.xlabel('Language (Prompt Translation)', fontsize=12)
        plt.ylabel('Expected Score (1-7 Likert Scale)', fontsize=12)
        
        # Position legend outside the plot area to prevent data occlusion
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
        plt.tight_layout()
        
        output_filename = f'results_boxplot_{scale_name}.png'
        plt.savefig(output_filename, dpi=300)
        plt.close()