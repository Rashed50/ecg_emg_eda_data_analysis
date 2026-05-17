import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk
import seaborn as sns
from pathlib import Path

data_path = 'sbi_work/datasources/K02_StaEmdMnc.acq.csv'
def read_ecg_signal_from_csv():
    original_df = pd.read_csv(data_path)
    print(f'original data shape \n{original_df.shape}')
    ecg_signal = original_df['Channel ECG - CBLCFMA - Current Feedback Monito: 2868923 samples  2000.0 samples/sec  loaded: True'].values # extract only specified column/feature

    print(original_df[original_df['Channel Digital (STP Input 0): 2868923 samples  2000.0 samples/sec  loaded: True'] > 0])
    # Directly generate ecg_rpeaks that is also possible to generate using ecg_process
    rsignal, rpeaks = nk.ecg_peaks(ecg_signal,sampling_rate=2000)
    print(f'ECG R-Peaks indices \n{rpeaks['ECG_R_Peaks']}')

    # calculate difference of R peaks wave
    sampling_rate = rpeaks['sampling_rate']
    rr_intervals = np.diff(rpeaks['ECG_R_Peaks']) / sampling_rate * 1000
    #if rr interval between 600 and 1200 which would be normal resting heart rate range
    print(f'ECG R-Peaks intervals \n{rr_intervals}')
    #calculate HRV metrics
    hrv_metrics = nk.hrv(rpeaks,sampling_rate = sampling_rate)
    print(f'HRV metrics shape \n{hrv_metrics}')





def plot_ecg_signal_from_csv():
    original_df = pd.read_csv(data_path)
    ecg_signal = original_df['Channel ECG - CBLCFMA - Current Feedback Monito: 2868923 samples  2000.0 samples/sec  loaded: True'].values  # extract only specified column/feature

    # Compute relevant features ECG Signal
    signal,signal_info = nk.ecg_process(ecg_signal,sampling_rate=2000) # processing ECG information that will generate df of details of ECG data
    print(f'ECG signal shape \n{signal.shape}') # output is no of rows  and 19 features/column
    #print(f'ECG signal R-Peaks information \n{signal_info['ECG_R_Peaks']}') # ECG_R_Peaks,ECG_Q_Peaks,ECG_R_Onsets
    nk.ecg_plot(signal,info=signal_info)
    plt.show()

def read_eda_signal_from_csv():
    original_df = pd.read_csv(data_path)
    eda_signal_indices =original_df['Channel EDA - PPG  X  PPGED-R: 2868923 samples  2000.0 samples/sec  loaded: True']
    eda_signal,info = nk.eda_process(eda_signal_indices,sampling_rate=2000)
    print(f'EDA signal shape {eda_signal.shape}  \n all features are \n {eda_signal.columns} \n Mean value  \n {eda_signal.mean(axis=0)}')
    data_range = eda_signal.max() - eda_signal.min()
    print(f'Data range is \n {data_range} \n')
    print(eda_signal.describe())
   # nk.eda_plot(eda_signal,info=info)
   # plt.show()

    # Create Boxplot graph
    cols_to_plot = ['EDA_Raw', 'EDA_Clean', 'EDA_Tonic', 'EDA_Phasic']
    plt.figure(figsize=[10,6])
    sns.boxplot(data=eda_signal[cols_to_plot]*100)
    plt.ylabel("Microsiemens")
    plt.xlabel('EDA Index')
   # plt.ylim(-15, 40)  # To Focus on the realistic physiological range (0-20 muS)
    plt.show()

    # Phasic signal Key features Details
    phasic_signal = eda_signal["EDA_Phasic"]

    # Extract the peak-to-peak features, This returns a DataFrame where each row is one "spike" (SCR)
    scr_features = nk.eda_findpeaks(phasic_signal, sampling_rate=2000)

    # 4. View the specific metrics for each spike
    print(scr_features.keys())



def neurokit_default_ecg_data_analysis():
    #download sample data
    signal_data = nk.data('bio_eventrelated_100hz')
    print(f'neuro kit ecg data shape \n{signal_data.shape}\n all features are \n{signal_data.columns} \nMean value  \n{signal_data.mean(axis=0)}')

    # find the events, we have to specify whether to select events that are higher or below the threshold
    condition_list =  ["Negative", "Neutral", "Neutral", "Negative"]
    events = nk.events_find(signal_data['Photosensor'],threshold_keep='below',event_conditions=condition_list)
    print(f"ceg signal event conditions \n{events}")

    #plot the location of event with the signals
    plot = nk.events_plot(events,signal_data)
    plot.show()

    # process the signal of the channel
    data_clean , info = nk.bio_process(ecg=signal_data['ECG'],eda= signal_data['EDA'],rsp=signal_data['RSP'],keep=signal_data['Photosensor'], sampling_rate=100)

    #visualiza the channel
    print(f'data_clean shape \n{data_clean.columns}')





    # define window (-1s before evnet and 5s after event)
    epochs = nk.epochs_create(data_clean,events=events,sampling_rate=100,epochs_start=-1, epochs_end=5)
    # extract features for each epoch
    epoch_results = nk.ecg_analyze(epochs,sampling_rate=100)
    print(f'epoch_results shape \n{epoch_results.shape}\n all features are \n{epoch_results.columns} \n all values are \n{epoch_results}')




def read_fda_signal_from_csv():
    original_df = pd.read_csv(data_path)
    print(f'original data shape \n{original_df.shape}')
    emg_signal = original_df['Channel fEMG - EMG A  X  EMG2-R: 2868923 samples  2000.0 samples/sec  loaded: True'].values  # extract only specified column/feature

    print(original_df[original_df['Channel Digital (STP Input 0): 2868923 samples  2000.0 samples/sec  loaded: True'] > 0])
    # Directly generate ecg_rpeaks that is also possible to generate using ecg_process
    rsignal, rpeaks = nk.ecg_peaks(emg_signal, sampling_rate=2000)
    print(f'ECG R-Peaks indices \n{rpeaks['ECG_R_Peaks']}')

directory_path = "E:\\My_Work\\SBI_work\\CSV"
plot_base_path = "E:\\My_Work\\SBI_work\\CSV\\plts"
base_path = "E:\\My_Work\\SBI_work"

def create_file_path(new_directory_name):
    new_path = os.path.join(base_path, new_directory_name)
    if not os.path.exists(new_path):
        Path(new_path).mkdir(parents=True, exist_ok=True)
    return new_path

def read_files_process_emg_signal_and_create_csv_file():
    output_directory = create_file_path('process_CSV')
    for filename in os.listdir(directory_path):
        if filename.startswith('~$'):
            continue
        try:

            full_path = os.path.join(directory_path, filename)
            original_df = pd.read_csv(full_path)

            print(f"Processing {filename}, features length: {len(original_df.columns)}, total  {len(original_df)} rows found")
            #file_name = filename[:-3]+"_process.csv"
            new_path = os.path.join(output_directory,filename)
            features = original_df.columns
            emg_signal, info = nk.emg_process(original_df[features[3]], sampling_rate=2000)
            emg_signal.to_csv(new_path, index=False)

        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        except Exception as e:
            print(f"❓ Other Error on {filename}: {e}")

def read_all_files():
    for filename in os.listdir(directory_path):
        if filename.startswith('~$'):
            continue
        try:

            full_path = os.path.join(directory_path, filename)
            original_df = pd.read_csv(full_path)

            print(f"Processing {filename}, features length: {len(original_df.columns)}, total  {len(original_df)} rows found")
            file_name = f"{filename}.png"
            save_path = os.path.join(plot_base_path,file_name)
            create_scaling_plot(original_df,save_path)
           # create_subplots(original_df,save_path)
           # create_subplots1(original_df, save_path)

        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        except Exception as e:
            print(f"❓ Other Error on {filename}: {e}")


def manual_cleaning_and_process(df,save_path):
    features = df.columns
    #Manually clean with custom parameters
    custom_clean = nk.emg_clean(
        df[features[3]],
        sampling_rate=2000,
        highpass=20,  # Increase this if you have lots of low-frequency noise
        lowpass=400  # Standard for 2000Hz sampling
    )

    #Pass the ALREADY CLEANED signal to process
    # NeuroKit will detect it is already clean and skip the internal cleaning step
    emg_signal, info = nk.emg_process(custom_clean, sampling_rate=2000)

def create_plot(df,save_path):
    features = df.columns
    emg_signal, info = nk.emg_process(df[features[3]], sampling_rate=2000)
    #csv_path = save_path[:-3]+'csv'
   # emg_signal.to_csv(csv_path, index=False)

    firstPos =  (df[features[7]] > 0).idxmax()
    # mean_value = emg_signal['EMG_Amplitude'].mean()
    # emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > mean_value, mean_value * 1.5)
    m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
    plt.figure(figsize=(12, 4))
    plt.plot(m * 0.1 * df[features[7]][firstPos:] -m)
    plt.plot(m * 0.1 * df[features[8]][firstPos:] -m)
    plt.plot(m * 0.1 * df[features[9]][firstPos:] -m)
    plt.plot(m * 0.1 * df[features[10]][firstPos:] -m)
    plt.plot(emg_signal['EMG_Amplitude'][firstPos:])
    plt.title("EMG Signal with Digital Input")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.legend(['DI0','DI1','DI2','DI3'])
    plt.savefig(save_path)
   # plt.show()

def create_scaling_plot(df,save_path):
    features = df.columns
    emg_signal, info = nk.emg_process(df[features[3]], sampling_rate=2000)
    # csv_path = save_path[:-3]+'csv'
    # emg_signal.to_csv(csv_path, index=False)

    firstPos =  (df[features[7]] > 0).idxmax()
    mean_value = emg_signal['EMG_Amplitude'].mean()
    threshold_line = mean_value + mean_value/4
    noise_label = mean_value - mean_value/4
    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > threshold_line, threshold_line)

    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] < noise_label , 0)

    m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
    plt.figure(figsize=(12, 4))
    plt.plot(m * 0.1 * df[features[7]][firstPos:] -m)
    plt.plot(m * 0.1 * df[features[8]][firstPos:] -m)
    plt.plot(m * 0.1 * df[features[9]][firstPos:] -m)
    plt.plot(m * 0.1 * df[features[10]][firstPos:] -m)
    plt.plot(emg_signal['EMG_Amplitude'][firstPos:])

    # DRAW THE HORIZONTAL MEAN VALUE LINE
    plt.axhline(y=mean_value, color='r', linestyle='--', label=f'Mean Threshold ({mean_value:.4f})')
    # Draw a line at 0 to show the separation between DI and EMG
    plt.axhline(y=0, color='black', linewidth=0.8)

    plt.title("EMG Signal with Digital Input")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.legend(['DI0','DI1','DI2','DI3'],loc='upper right')
    plt.savefig(save_path)
   # plt.show()
def create_subplots(df, save_path):
    features = df.columns
    # Process EMG signal
    emg_signal, info = nk.emg_process(df[features[3]], sampling_rate=2000)


    # Finding the first occurrence where DI > 0
    firstPos = (df[features[7]] > 0).idxmax()
    mean_value = emg_signal['EMG_Amplitude'].mean()
    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > mean_value, mean_value * 1.5)

    # Create a figure with 2 rows (1 for EMG, 1 for Digital Inputs)
    # sharex=True ensures that zooming or scrolling on one affects the other
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Plot 1: EMG Amplitude (Top)
    ax1.plot(emg_signal['EMG_Amplitude'][firstPos:], color='magenta', linewidth=0.8)
    ax1.set_title("EMG Signal Amplitude")
    ax1.set_ylabel("Amplitude")
    ax1.ylim(0, -.00005)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Digital Inputs (Bottom)
    # We remove the "-m" offset here so they start at 0
    ax2.plot(df[features[7]][firstPos:], label='DI0')
    ax2.plot(df[features[8]][firstPos:], label='DI1')
    ax2.plot(df[features[9]][firstPos:], label='DI2')
    ax2.plot(df[features[10]][firstPos:], label='DI3')

    ax2.set_title("Digital Inputs (Triggers)")
    ax2.set_xlabel("Samples")
    ax2.set_ylabel("Logic Level")
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    # Adjust layout to prevent title overlap
    plt.tight_layout()
    plt.savefig(save_path)


def create_subplots1(df, save_path):
    features = df.columns
    # 1. Process EMG signal
    emg_signal, info = nk.emg_process(df[features[3]], sampling_rate=2000)

    # 2. Smooth the signal (Moving Average)
    # window_size=100 is roughly 50ms at 2000Hz. Increase for more smoothness.
    smoothed_emg = emg_signal['EMG_Amplitude'].rolling(window=100, center=True).mean()

    # 3. Min-Max Normalization (0 to 1 scale)
    emg_min = smoothed_emg.min()
    emg_max = smoothed_emg.max()
    normalized_emg = (smoothed_emg - emg_min) / (emg_max - emg_min)

    # 4. Find Mean of the normalized signal to highlight it
    mean_val = normalized_emg.mean()

    # 5. Plotting
    firstPos = (df[features[7]] > 0).idxmax()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # Top Plot: Normalized & Smoothed EMG
    ax1.plot(normalized_emg[firstPos:], color='magenta', label='Smoothed EMG')
    # Draw a horizontal line at the mean
    ax1.axhline(y=mean_val, color='black', linestyle='--', label=f'Mean ({mean_val:.2f})')

    ax1.fill_between(normalized_emg.index[firstPos:], mean_val, normalized_emg[firstPos:],
                     where=(normalized_emg[firstPos:] > mean_val),
                     color='magenta', alpha=0.3, label='Above Mean')

    ax1.set_title("Normalized and Smoothed EMG Envelope")
    ax1.set_ylabel("Normalized Amplitude (0-1)")
    ax1.legend()

    # Bottom Plot: Digital Inputs
    ax2.plot(df[features[7]][firstPos:], label='DI0')
    ax2.plot(df[features[8]][firstPos:], label='DI1')
    ax2.plot(df[features[9]][firstPos:], label='DI2')
    ax2.plot(df[features[10]][firstPos:], label='DI3')
    # Move the label to the bottom (0.05 height)
    ax2.yaxis.set_label_coords(-0.08, 0.05)
    ax2.set_ylabel("Logic Level")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)


if __name__ == '__main__':
    print('I am running...')

    #read_ecg_signal_from_csv()
    #plot_ecg_signal_from_csv()
    # read_eda_signal_from_csv()

    #neurokit_default_ecg_data_analysis()
    #read_eda_signal_from_csv()
    #read_fda_signal_from_csv()
    # read_all_files()
    read_files_process_emg_signal_and_create_csv_file()


    print('I am done.')

