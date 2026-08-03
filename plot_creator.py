from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from pandas.core.interchange.dataframe_protocol import DataFrame
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
import seaborn as sns

import os
import pandas as pd

import neurokit2 as nk
from neurokit2 import emg_amplitude
from numpy.matlib import empty
from scipy.signal import butter, filtfilt
from pathlib import Path




class PlotCreator:

    def create_plot(df, save_path):
        features = df.columns
        emg_signal, info = nk.emg_process(df[features[3]], sampling_rate=2000)
        # csv_path = save_path[:-3]+'csv'
        # emg_signal.to_csv(csv_path, index=False)

        firstPos = (df[features[7]] > 0).idxmax()
        # mean_value = emg_signal['EMG_Amplitude'].mean()
        # emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > mean_value, mean_value * 1.5)
        m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
        plt.figure(figsize=(12, 4))
        plt.plot(m * 0.1 * df[features[7]][firstPos:] - m)
        plt.plot(m * 0.1 * df[features[8]][firstPos:] - m)
        plt.plot(m * 0.1 * df[features[9]][firstPos:] - m)
        plt.plot(m * 0.1 * df[features[10]][firstPos:] - m)
        plt.plot(emg_signal['EMG_Amplitude'][firstPos:])
        plt.title("EMG Signal with Digital Input")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.legend(['DI0', 'DI1', 'DI2', 'DI3'])
        plt.savefig(save_path)
        plt.close()


    def create_ploynomial_reg_plot_on_features_data(self,x,y,output_path):


        # Create smooth x values
        x_smooth = np.linspace(x.min(), x.max(), 300)

        # Polynomial fitting (degree 3-5 works well)
        degree = 4
        coefficients = np.polyfit(x, y, degree)
        poly = np.poly1d(coefficients)
        y_smooth = poly(x_smooth)

        plt.figure(figsize=(12, 6))
        plt.scatter(x, y, color='red', alpha=0.7, label='Original Data', s=50)
        plt.plot(x_smooth, y_smooth, 'b-', linewidth=2, label=f'Polynomial Degree {degree}')
        plt.xlabel('X Values')
        plt.ylabel('Y Values')
        plt.title('Smoothed Plot using Polynomial Regression')
        plt.legend()
        plt.savefig(output_path)
        plt.close()

    def create_moving_average_plot_on_features_data(self,x,y,output_path):

        # Sort by x
        sort_idx = np.argsort(x)
        x_sorted = x[sort_idx]
        y_sorted = y[sort_idx]

        # Apply moving average
        window_size = 3  # Adjust for more/less smoothing
        y_smoothed = uniform_filter1d(y_sorted, size=window_size, mode='nearest')

        plt.figure(figsize=(12, 6))
        plt.scatter(x, y, color='red', alpha=0.5, label='Original Data', s=50)
        plt.plot(x_sorted, y_smoothed, 'g-', linewidth=2, label=f'Moving Average (window={window_size})')
        plt.xlabel('X Values')
        plt.ylabel('Y Values')
        plt.title('Smoothed Plot using Moving Average')
        plt.legend()
        plt.savefig(output_path)
        plt.close()


    def create_bar_plot_on_features_data(self,x,y,output_path):
        indices = np.arange(len(x))
        plt.figure(figsize=(14, 6))
        width = 0.35  # Width of bars
        # Create bar chart
        bars1 = plt.bar(indices - width / 2, x, width, label='X Values', color='steelblue', alpha=0.7)
        bars2 = plt.bar(indices + width / 2, y, width, label='Y Values', color='coral', alpha=0.7)

        plt.xlabel('Digital Input Sequence')
        plt.ylabel('Duration [ms]')
        plt.title('Comparison of Digital Input Script vs. Duration')
        plt.xticks(indices, [f'{i + 1}' for i in indices], rotation=45)
        plt.legend()
        plt.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()



    @staticmethod
    def create_scatter_plot_on_6transition_data(tran_df, output_path):
        # Note: Always wrap each condition in parentheses when using & in Pandas

        # plt.figure(figsize = (12,8))
        fig, ax = plt.subplots(3, 2, figsize=(8, 8))
        # Create color mapping for control_label
        color_map = {'Control': 'green', 'Patient': 'blue'}  # k=control, p=patient
        color_legend_elements = [
            Patch(facecolor='green', label='Control (k)'),
            Patch(facecolor='blue', label='Patient (p)')
        ]

        # Neutral to Positive
        neut_pos_df = tran_df[(tran_df['tran_A'] == 'Neu') & (tran_df['tran_B'] == 'Pos')]
        colors = neut_pos_df['Group_Label'].map(color_map)

        #print(f"Neut to pos:\n{neut_pos_df}")
        ax[0, 0].scatter(neut_pos_df['script_B_duration'], neut_pos_df['script_A_duration'],c=colors)
        ax[0, 0].set_title("Neut to Pos")
        ax[0, 0].set_xlabel("script_B_duration")
        ax[0, 0].set_ylabel("script_A_duration")
        ax[0, 0].legend(handles=color_legend_elements)

        # Positive to Neutral
        pos_neut_df = tran_df[(tran_df['tran_A'] == 'Pos') & (tran_df['tran_B'] == 'Neu')]
        colors = pos_neut_df['Group_Label'].map(color_map)
        #print(f"Pos to Neut: \n{pos_neut_df}")
        ax[0, 1].scatter(pos_neut_df['script_B_duration'], pos_neut_df['script_A_duration'],c=colors)
        ax[0, 1].set_title("Pos to Neut")
        ax[0, 1].set_xlabel("script_B_duration")
        ax[0, 1].set_ylabel("script_A_duration")
        ax[0, 1].legend(handles=color_legend_elements)

        # Positive to Negative
        pos_neg_df = tran_df[(tran_df['tran_A'] == 'Pos') & (tran_df['tran_B'] == 'Neg')]
        colors = pos_neg_df['Group_Label'].map(color_map)

        #print(f"Pos to Neg: \n{pos_neg_df}")
        ax[1, 0].scatter(pos_neg_df['script_B_duration'], pos_neg_df['script_A_duration'],c=colors)
        ax[1, 0].set_title("Pos to Neg")
        ax[1, 0].set_xlabel("script_B_duration")
        ax[1, 0].set_ylabel("script_A_duration")
        ax[1, 0].legend(handles=color_legend_elements)

        # Negative to Positive
        neg_pos_df = tran_df[(tran_df['tran_A'] == 'Neg')]
        neg_pos_df = neg_pos_df[(neg_pos_df['tran_B'] == 'Pos')]
        colors = neg_pos_df['Group_Label'].map(color_map)
        #print(f"Neg to Pos: \n{neg_pos_df}")
        ax[1, 1].scatter(neg_pos_df['script_B_duration'], neg_pos_df['script_A_duration'],c=colors)
        ax[1, 1].set_title("Neg to Pos")
        ax[1, 1].set_xlabel("script_B_duration")
        ax[1, 1].set_ylabel("script_A_duration")
        ax[1, 1].legend(handles=color_legend_elements)

        # Neutral to Negative
        neut_neg_df = tran_df[(tran_df['tran_A'] == 'Neu') & (tran_df['tran_B'] == 'Neg')]
        colors = neut_neg_df['Group_Label'].map(color_map)
        # print(f"Neut to Neg: \n{neut_neg_df}")
        ax[2, 0].scatter(neut_neg_df['script_B_duration'], neut_neg_df['script_A_duration'],c=colors)
        ax[2, 0].set_title("Neut to Neg")
        ax[2, 0].set_xlabel("script_B_duration")
        ax[2, 0].set_ylabel("script_A_duration")
        ax[2, 0].legend(handles=color_legend_elements)

        # Negative to Neutral
        neg_neut_df = tran_df[(tran_df['tran_A'] == 'Neg') & (tran_df['tran_B'] == 'Neu')]
        colors = neg_neut_df['Group_Label'].map(color_map)
        #print(f"Neg to Neut: \n{neg_neut_df}")
        ax[2, 1].scatter(neg_neut_df['script_B_duration'], neg_neut_df['script_A_duration'],c=colors)
        ax[2, 1].set_title("Neg to Neut")
        ax[2, 1].set_xlabel("script_B_duration")
        ax[2, 1].set_ylabel("script_A_duration")
        ax[2, 1].legend(handles=color_legend_elements)

        plt.tight_layout()
        if output_path is not None:
            plt.savefig(output_path)
        else:
            plt.show()
        plt.close()

    @staticmethod
    def create_lineplot_on_6transition_data(tran_df, output_path):
        # Note: Always wrap each condition in parentheses when using & in Pandas

        # plt.figure(figsize = (12,8))
        fig, ax = plt.subplots(3, 2, figsize=(12, 10))

        # Neutral to Positive
        neut_pos_df = tran_df[(tran_df['tran_A'] == 'Neu')]
        neut_pos_df = neut_pos_df[neut_pos_df['tran_B'] == 'Pos']
       # print(f"Neut to pos:\n{neut_pos_df}")
        ax[0, 0].plot(neut_pos_df['script_B_duration'], neut_pos_df['script_A_duration'],linestyle='--', marker='o', color='r')
        ax[0, 0].set_title("Neut to Pos")
        ax[0, 0].set_xlabel("script_B_duration")
        ax[0, 0].set_ylabel("script_A_duration")

        # Positive to Neutral
        pos_neut_df = tran_df[(tran_df['tran_A'] == 'Pos')]
        pos_neut_df = pos_neut_df[(pos_neut_df['tran_B'] == 'Neu')]
       # print(f"Pos to Neut: \n{pos_neut_df}")
        ax[0, 1].plot(pos_neut_df['script_B_duration'], pos_neut_df['script_A_duration'],linestyle='--', marker='o', color='r')
        ax[0, 1].set_title("Pos to Neut")
        ax[0, 1].set_xlabel("script_B_duration")
        ax[0, 1].set_ylabel("script_A_duration")

        # Positive to Negative
        pos_neg_df = tran_df[(tran_df['tran_A'] == 'Pos')]
        pos_neg_df = pos_neg_df[(pos_neg_df['tran_B'] == 'Neg')]
      #  print(f"Pos to Neg: \n{pos_neg_df}")
        ax[1, 0].plot(pos_neg_df['script_B_duration'], pos_neg_df['script_A_duration'],linestyle='--', marker='o', color='r')
        ax[1, 0].set_title("Pos to Neg")
        ax[1, 0].set_xlabel("script_B_duration")
        ax[1, 0].set_ylabel("script_A_duration")

        # Negative to Positive
        neg_pos_df = tran_df[(tran_df['tran_A'] == 'Neg')]
        neg_pos_df = neg_pos_df[(neg_pos_df['tran_B'] == 'Pos')]
       # print(f"Neg to Pos: \n{neg_pos_df}")
        ax[1, 1].plot(neg_pos_df['script_B_duration'], neg_pos_df['script_A_duration'],linestyle='--', marker='o', color='r')
        ax[1, 1].set_title("Neg to Pos")
        ax[1, 1].set_xlabel("script_B_duration")
        ax[1, 1].set_ylabel("script_A_duration")

        # Neutral to Negative
        neut_neg_df = tran_df[(tran_df['tran_A'] == 'Neu')]
        neut_neg_df = neut_neg_df[(neut_neg_df['tran_B'] == 'Neg')]
       # print(f"Neut to Neg: \n{neut_neg_df}")
        ax[2, 0].plot(neut_neg_df['script_B_duration'], neut_neg_df['script_A_duration'],linestyle='--', marker='o', color='r')
        ax[2, 0].set_title("Neut to Neg")
        ax[2, 0].set_xlabel("script_B_duration")
        ax[2, 0].set_ylabel("script_A_duration")

        # Negative to Neutral
        neg_neut_df = tran_df[(tran_df['tran_A'] == 'Neg')]
        neg_neut_df = neg_neut_df[(neg_neut_df['tran_B'] == 'Neu')]
       # print(f"Neg to Neut: \n{neg_neut_df}")
        ax[2, 1].plot(neg_neut_df['script_B_duration'], neg_neut_df['script_A_duration'],linestyle='--', marker='o', color='r')
        ax[2, 1].set_title("Neg to Neut")
        ax[2, 1].set_xlabel("script_B_duration")
        ax[2, 1].set_ylabel("script_A_duration")
        plt.ylim(bottom=0)
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()


    @staticmethod
    def create_bar_plot_on_6transition_data(tran_df, output_path):
        # Note: Always wrap each condition in parentheses when using & in Pandas

        # plt.figure(figsize = (12,8))
        fig, ax = plt.subplots(3, 2, figsize=(8, 8))

        # Neutral to Positive
        neut_pos_df = tran_df[(tran_df['tran_A'] == 'Neu')]
        neut_pos_df = neut_pos_df[neut_pos_df['tran_B'] == 'Pos']
        print(f"Neut to pos:\n{neut_pos_df}")
        ax[0, 0].plot(neut_pos_df['script_B_duration'], neut_pos_df['script_A_duration'],kind="bar",width=0.1, )
        ax[0, 0].set_title("Neut to Pos")
        ax[0, 0].set_xlabel("script_B_duration")
        ax[0, 0].set_ylabel("script_A_duration")

        # Positive to Neutral
        pos_neut_df = tran_df[(tran_df['tran_A'] == 'Pos')]
        pos_neut_df = pos_neut_df[(pos_neut_df['tran_B'] == 'Neu')]
        print(f"Pos to Neut: \n{pos_neut_df}")
        ax[0, 1].plot(pos_neut_df['script_B_duration'], pos_neut_df['script_A_duration'],kind="bar",width=0.1, )
        ax[0, 1].set_title("Pos to Neut")
        ax[0, 1].set_xlabel("script_B_duration")
        ax[0, 1].set_ylabel("script_A_duration")

        # Positive to Negative
        pos_neg_df = tran_df[(tran_df['tran_A'] == 'Pos')]
        pos_neg_df = pos_neg_df[(pos_neg_df['tran_B'] == 'Neg')]
        print(f"Pos to Neg: \n{pos_neg_df}")
        ax[1, 0].plot(pos_neg_df['script_B_duration'], pos_neg_df['script_A_duration'],kind="bar",width=0.1, )
        ax[1, 0].set_title("Pos to Neg")
        ax[1, 0].set_xlabel("script_B_duration")
        ax[1, 0].set_ylabel("script_A_duration")

        # Negative to Positive
        neg_pos_df = tran_df[(tran_df['tran_A'] == 'Neg')]
        neg_pos_df = neg_pos_df[(neg_pos_df['tran_B'] == 'Pos')]
        print(f"Neg to Pos: \n{neg_pos_df}")
        ax[1, 1].plot(neg_pos_df['script_B_duration'], neg_pos_df['script_A_duration'],kind="bar",width=0.1, )
        ax[1, 1].set_title("Neg to Pos")
        ax[1, 1].set_xlabel("script_B_duration")
        ax[1, 1].set_ylabel("script_A_duration")

        # Neutral to Negative
        neut_neg_df = tran_df[(tran_df['tran_A'] == 'Neu')]
        neut_neg_df = neut_neg_df[(neut_neg_df['tran_B'] == 'Neg')]
        print(f"Neut to Neg: \n{neut_neg_df}")
        ax[2, 0].plot(neut_neg_df['script_B_duration'], neut_neg_df['script_A_duration'],kind="bar",width=0.1, )
        ax[2, 0].set_title("Neut to Neg")
        ax[2, 0].set_xlabel("script_B_duration")
        ax[2, 0].set_ylabel("script_A_duration")

        # Negative to Neutral
        neg_neut_df = tran_df[(tran_df['tran_A'] == 'Neg')]
        neg_neut_df = neg_neut_df[(neg_neut_df['tran_B'] == 'Neu')]
        print(f"Neg to Neut: \n{neg_neut_df}")
        ax[2, 1].bar(neg_neut_df['script_B_duration'], neg_neut_df['script_A_duration'],width=0.5, )
        ax[2, 1].set_title("Neg to Neut")
        ax[2, 1].set_xlabel("script_B_duration")
        ax[2, 1].set_ylabel("script_A_duration")

        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()

    @staticmethod
    def create_boxplot_on_3transition_data(tran_df,output_path):

        tran_df["transition"] = tran_df["tran_A"] + "→" + tran_df["tran_B"]

        plt.figure(figsize=(10, 6))
        sns.boxplot(
            data=tran_df,
            x="transition",
            y="script_B_duration"
        )
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        # plt.savefig(output_path)
        plt.close()

    def trand_line(self,tran_df):
        plt.figure(figsize=(10, 6))
        sns.lmplot(
            data=tran_df,
            x="script_B_duration",
            y="script_A_duration",
            hue="tran_A",
            height=6
        )
        plt.xticks(rotation=90)
        plt.show()

        sns.kdeplot(
            data=tran_df,
            x="script_B_duration",
            y="script_A_duration",
            fill=True
        )
        plt.show()

    def create_1avg_scaling_plot(emg_signal, save_path):
        features = emg_signal.columns
        f_index = 6  # digital input-1 index
        firstPos = (emg_signal[features[f_index]] > 0).idxmax()
        emg_signal['EMG_Amplitude'] = np.square(
            emg_signal['EMG_Amplitude'][firstPos:])  # squaring the value to optimize noise lable

        mean_value = emg_signal['EMG_Amplitude'][firstPos:].mean()
        std = np.std(emg_signal['EMG_Amplitude'][firstPos:])
        print(f'Mean value: {mean_value}')
        threshold_line = mean_value + mean_value / 4
        noise_label = mean_value - mean_value / 4
        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > threshold_line,
                                                                       threshold_line)

        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] < noise_label, 0)

        m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
        plt.figure(figsize=(12, 4))
        plt.plot(m * 0.1 * emg_signal[features[f_index]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 1]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 2]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 3]][firstPos:] - m, label='DI0')
        plt.plot(emg_signal['EMG_Amplitude'][firstPos:])

        # DRAW THE HORIZONTAL MEAN VALUE LINE
        plt.axhline(y=mean_value, color='r', linestyle='--', label=f'Mean\n({mean_value:.7f})')
        plt.axhline(y=noise_label, color='g', linestyle='--', label=f'Noise Label\n({noise_label:.7f})')
        # Draw a line at 0 to show the separation between DI and EMG
        plt.axhline(y=0, color='black', linewidth=0.5)

        plt.title("EMG Signal with Digital Input")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.legend(loc='upper right')
        plt.savefig(save_path)
        plt.close()

    def create_0_2_avg_scaling_plot(emg_signal, save_path):
        features = emg_signal.columns
        f_index = 6  # digital input-1 index, for process using library it should be 6
        firstPos = (emg_signal[features[f_index]] > 0).idxmax()
        emg_signal['EMG_Amplitude'] = np.square(
            emg_signal['EMG_Amplitude'][firstPos:])  # squaring the value to optimize noise lable
        mean_value = emg_signal['EMG_Amplitude'][firstPos:].mean()
        std_value = emg_signal['EMG_Amplitude'][firstPos:].std()

        threshold_line = mean_value + 2 * std_value
        print(f'Mean value: {mean_value} Std. Dev.: {std_value}')
        noise_label = 0
        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > threshold_line,
                                                                       threshold_line)

        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] <= noise_label, 0)

        m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
        plt.close('all')
        plt.figure(figsize=(12, 4))
        plt.plot(m * 0.1 * emg_signal[features[f_index]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 1]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 2]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 3]][firstPos:] - m, label='DI0')
        plt.plot(emg_signal['EMG_Amplitude'][firstPos:])

        # DRAW THE HORIZONTAL MEAN VALUE LINE
        plt.axhline(y=threshold_line, color='r', linestyle='--', label=f'threshold\n({threshold_line:.7f})')
        plt.axhline(y=mean_value, color='r', linestyle='--', label=f'Mean\n({mean_value:.7f})')
        # plt.axhline(y=noise_label, color='g', linestyle='--', label=f'Noise Label ({noise_label})')
        # Draw a line at 0 to show the separation between DI and EMG
        plt.axhline(y=0, color='black', linewidth=0.5)

        plt.title("EMG Signal with Digital Input")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.legend(loc='upper right')
        plt.savefig(save_path)
        plt.close()  # Close the figure

    def create_2_2_avg_scaling_plot(emg_signal, save_path):
        features = emg_signal.columns

        f_index = 6  # digital input-1 index
        firstPos = (emg_signal[features[f_index]] > 0).idxmax()
        emg_signal['EMG_Amplitude'] = np.square(
            emg_signal['EMG_Amplitude'][firstPos:])  # squaring the value to optimize noise label
        mean_value = emg_signal['EMG_Amplitude'][firstPos:].mean()

        threshold_line = mean_value * 2
        noise_label = -1 * mean_value * 2
        print(f'threshold value {threshold_line}, Mean value: {mean_value} , Noise Label: {noise_label}')
        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] >= threshold_line,
                                                                       threshold_line)

        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] <= noise_label,
                                                                       noise_label)

        m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
        plt.figure(figsize=(12, 4))
        plt.plot(m * 0.1 * emg_signal[features[f_index]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 1]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 2]][firstPos:] - m, label='DI0')
        plt.plot(m * 0.1 * emg_signal[features[f_index + 3]][firstPos:] - m, label='DI0')
        plt.plot(emg_signal['EMG_Amplitude'][firstPos:])

        # DRAW THE HORIZONTAL MEAN VALUE LINE
        plt.axhline(y=mean_value, color='r', linestyle='--', label=f'Mean\n({mean_value:.7f})')
        plt.axhline(y=noise_label, color='g', linestyle='--', label=f'Noise Label\n({noise_label:.7f})')
        # Draw a line at 0 to show the separation between DI and EMG
        plt.axhline(y=0, color='black', linewidth=0.5)

        plt.title("EMG Signal with Digital Input")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.legend(loc='upper right')
        plt.savefig(save_path)
        plt.close()

    def create_line_plot(emg_signal, save_path):
        features = emg_signal.columns
        f_index = 6  # digital input-1 index
        firstPos = (emg_signal[features[f_index]] > 0).idxmax()

        emg_signal['EMG_Amplitude'] = np.square(
            emg_signal['EMG_Amplitude'][firstPos:])  # squaring the value to optimize noise lable

        mean_value = emg_signal['EMG_Amplitude'][firstPos:].mean()
        print(f'Mean value: {mean_value}')
        threshold_line = mean_value + mean_value / 4
        noise_label = mean_value - mean_value / 4
        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > threshold_line,
                                                                       threshold_line)

        emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] < noise_label, 0)

        m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
        plt.figure(figsize=(12, 4))
        # plt.plot(m * 0.1 * emg_signal[features[f_index]][firstPos:] -1 , label='DI0')
        # plt.plot(m * 0.1 * emg_signal[features[f_index + 1]][firstPos:] -1 , label='DI0')
        # plt.plot(m * 0.1 * emg_signal[features[f_index + 2]][firstPos:] -1, label='DI0')
        # plt.plot(m * 0.1 * emg_signal[features[f_index + 3]][firstPos:] -1 , label='DI0')
        plt.plot(emg_signal['EMG_Activity'][firstPos: firstPos + 100000], linestyle='-', label='Smoothed EMG')

        plt.title("EMG Signal with Digital Input")
        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.legend(loc='upper right')
        plt.savefig(save_path)
        plt.close()




class EDAPlotCreator:

    def create_plot_on_process_signal(self,eda_signal):
        fig, axes = plt.subplots(nrows=2, ncols=1, figsize=[10, 8], sharex=True)

        eda_columns = {
            'EDA_Tonic': {'color': 'b', 'label': 'EDA Tonic'},
            'EDA_Phasic': {'color': 'g', 'label': 'EDA Phasic'},
           # 'EDA_Clean': {'color': 'y', 'label': 'EDA Clean'},
           # 'EDA_Raw': {'color': 'r', 'label': 'EDA Raw'}
        }

        start_posi = 0
        end_posi = int(eda_signal.shape[0] / 10)

        for i, (col, config) in enumerate(eda_columns.items()):
            axes[i].plot(eda_signal[col][start_posi:end_posi],
                         color=config['color'],
                         label=config['label'])
            axes[i].set_ylabel(config['label'])
            axes[i].grid(True)
            axes[i].legend(loc='upper right')

        axes[-1].set_xlabel('Sample Time')  # Only set xlabel on the last subplot

        plt.tight_layout()
        plt.show()
        #
        start_posi = 0
        end_posi = int(eda_signal.shape[0]/4)
        fig, ax = plt.subplots(nrows=1, ncols=1, figsize=[10,12])
        ax[0].plot(eda_signal['EDA_Tonic'][:],color='b')
        ax[0].legend(['EDA Tonic', 'EDA Amplitude'])
        ax[0].set_ylabel('EDA Tonic')
        ax[0].set_xlabel('Sample Time')
        ax[0].grid(True)

        plt.show()

    def create_phasic_signal_plot(self,eda_signal):
        features = eda_signal.columns
        f_index = 6  # digital_input_1

        plt.figure(figsize=(10, 6))

        # Scale EMG signal to reduce height
        eda_scale = 0.1  # Adjust this value (0.01 to 0.05 works well)
        plt.plot(eda_signal['EDA_Phasic']*.001, label='EDA_Phasic')

        # Calculate m based on scaled EMG
        m = 0.2 * max(eda_signal['EDA_Phasic']) * eda_scale

        start_position = 0
        end_position = int(eda_signal.shape[0] / 1)

        # Plot digital inputs with proper scaling
        plt.plot(m * 0.1 * eda_signal[features[f_index]][start_position:end_position] - m, label='DI0')
        plt.plot(m * 0.1 * eda_signal[features[f_index + 1]][start_position:end_position] - m, label='DI1')
        plt.plot(m * 0.1 * eda_signal[features[f_index + 2]][start_position:end_position] - m, label='DI2')
        plt.plot(m * 0.1 * eda_signal[features[f_index + 3]][start_position:end_position] - m, label='DI3')

        plt.legend(loc='best')
        plt.xlabel('Sample Time')
        plt.ylabel('Amplitude')
        plt.title('EDA_Phasic with Digital Inputs')
        plt.grid(True)
        plt.show()

    def create_event_plot(self,onsets,offsets,eda_phasic_signal):
        plt.figure(figsize=(10, 6))
        y=eda_phasic_signal['EDA_Phasic'][onsets[0]:offsets[0]]
        plt.plot(y,label='Onsets')
        plt.show()

    def create_single_event_plot(self, onsets, offsets, eda_phasic_signal):

        onset = onsets[0]
        offset = offsets[0]

        # Complete signal
        signal = eda_phasic_signal["EDA_Phasic"].values

        # Extract one SCR event
        event = signal[onset:offset + 1]
        print(f'events details {event}')

        # Time axis relative to onset
        x = np.arange(len(event))


        # Peak index (relative to event)
        peak_idx = np.argmax(event)
        peak_value = event[peak_idx]

        # Recovery (50% of peak)
        recovery_level = peak_value * 0.5

        after_peak = event[peak_idx:]

        recovery_idx = None
        for i, value in enumerate(after_peak):
            if value <= recovery_level:
                recovery_idx = peak_idx + i
                break

        plt.figure(figsize=(12, 6))

        plt.plot(x, event, color='blue', linewidth=2)

        # Onset
        plt.scatter(0, event[0], color='green', s=80, label='Onset')
        plt.annotate("Onset",
                     (0, event[0]),
                     xytext=(5, 15),
                     textcoords="offset points")

        # Peak
        plt.scatter(peak_idx, peak_value, color='red', s=80, label='Peak')
        plt.annotate("Peak",
                     (peak_idx, peak_value),
                     xytext=(5, 15),
                     textcoords="offset points")

        # Recovery
        if recovery_idx is not None:
            plt.scatter(recovery_idx,
                        event[recovery_idx],
                        color='yellow',
                        s=80,
                        label='Recovery')

            plt.annotate("Recovery",
                         (recovery_idx, event[recovery_idx]),
                         xytext=(5, -20),
                         textcoords="offset points")

        # Rise time
        plt.annotate("",
                     xy=(peak_idx, peak_value),
                     xytext=(0, peak_value),
                     arrowprops=dict(arrowstyle="<->"))

        plt.text(peak_idx / 2,
                 peak_value + 0.01,
                 f"Rise Time = {peak_idx / 2000:.2f}s",
                 ha='center')

        # Recovery time
        if recovery_idx is not None:
            plt.annotate("",
                         xy=(recovery_idx, recovery_level),
                         xytext=(peak_idx, recovery_level),
                         arrowprops=dict(arrowstyle="<->"))

            plt.text((peak_idx + recovery_idx) / 2,
                     recovery_level - 0.02,
                     f"Recovery = {(recovery_idx - peak_idx) / 2000:.2f}s",
                     ha='center')

        plt.xlabel("Samples Time")
        plt.ylabel("Phasic EDA (Amplitude)")
        plt.title("Single SCR Event")
        plt.legend()
        plt.grid(True)

        plt.show()

    def create_all_events_plot(self, onsets, offsets, eda_phasic_signal):

        start_posi = 0
        end_posi = int(eda_phasic_signal.shape[0] / 10)

        signal = eda_phasic_signal["EDA_Phasic"].values

        # Detect peaks (or use your previously detected peaks)
        peaks, _ = find_peaks(signal, prominence=0.02, distance=2000)

        plt.figure(figsize=(16, 6))

       # plt.plot(signal, color='blue', label='EDA Phasic')

        # Onsets
        plt.scatter(onsets,
                    signal[onsets],
                    color='green',
                    marker='o',
                    s=40,
                    label='Onsets')

        # Peaks
        plt.scatter(peaks,
                    signal[peaks],
                    color='red',
                    marker='^',
                    s=50,
                    label='Peaks')

        # Offsets
        plt.scatter(offsets,
                    signal[offsets],
                    color='purple',
                    marker='x',
                    s=50,
                    label='Offsets')

        plt.xlabel("Samples")
        plt.ylabel("Amplitude")
        plt.title("Detected SCR Events")
        plt.legend()
        plt.grid(True)
        plt.show()







