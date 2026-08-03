import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk
import seaborn as sns
from scipy.signal import butter, filtfilt,sosfiltfilt,find_peaks
from scipy.ndimage import uniform_filter1d
import scipy.ndimage as ndimage
from pathlib import Path
from plot_creator import  EDAPlotCreator

data_path = 'sbi_work/datasources/K02_StaEmdMnc.acq.csv'


directory_path = "D:\\My_Work\\SBI_work\\CSV"
plot_base_path = "D:\\My_Work\\SBI_work\\CSV\\plts"
base_path = "D:\\My_Work\\SBI_work"
# digital_input_0 = "Channel Digital (STP Input 0): 2768429 samples  2000.0 samples/sec  loaded: True"
# new_features = ['Script', 'script_A_duration', 'script_A_events', 'script_B_duration', 'script_B_events','tran_A','tran_B']


def create_file_path(new_directory_name):
    new_path = os.path.join(base_path, new_directory_name)
    if not os.path.exists(new_path):
        Path(new_path).mkdir(parents=True, exist_ok=True)
    return new_path

def butter_lowpass_filter(data, cutoff, fs, order=4):
    """
    A low-pass filter is a filter that passes signals with a frequency lower than a selected cutoff frequency and attenuates
    signals with frequencies higher than the cutoff frequency.

    :param data: Array-like, the signal to filter.
    :param cutoff: Float, the cutoff frequency in Hz.
    :param fs: Float, the sampling rate in Hz.
    :param order: Int, the order of the filter (steepness).
    :return: Array, the filtered signal.
    """
    nyquist = 0.5 * fs  # Nyquist frequency
    normal_cutoff = cutoff / nyquist

    # Get the filter coefficients (b, a)
    # butter: Designs the filter by calculating the numerator/লব (b) and denominator/হর (a)  (a) polynomials/বহুপদী based on the filter order (steepness) and cutoff frequencies
    b, a = butter(order, normal_cutoff, btype='low', analog=False)

    # Apply the filter forward and backward
    y = filtfilt(b, a, data)
    return y


def butter_highpass_filter(data, cutoff, fs, order=4):
    """
    Applies a zero-phase high-pass Butterworth filter. A high-pass filter removes low-frequency drift or baseline wander and lets higher frequencies pass through
    :param data: Array of signal data.
    :param cutoff: Cutoff frequency in Hz (frequencies below this are attenuated/removed).
    :param fs: Sampling rate of the data in Hz.
    :param order: Filter order (steepness).
    :return: Filtered signal array.
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist

    # Use output='sos' instead of b, a for numerical stability,For higher-order filters, it is best practice to use Second-Order Sections (output='sos') with sosfiltfilt to prevent numerical instability.
    sos = butter(order, normal_cutoff, btype='high', analog=False, output='sos')

    # Apply zero-phase filtering,
    filtered_data = sosfiltfilt(sos, data)
    return filtered_data


def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """
    Applies a zero-phase band-pass Butterworth filter. A band-pass filter isolates a specific frequency range, removing both low-frequency drift and high-frequency noise
    :param data: Array of signal data.
    :param lowcut: Lower cutoff frequency in Hz.
    :param highcut: Upper cutoff frequency in Hz.
    :param fs: Sampling rate of the data in Hz.
    :param order: Filter order (steepness).
    :return: Filtered signal array.
    """
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist

    # Pass a list of [low, high] for the critical frequencies
    sos = butter(order, [low, high], btype='band', analog=False, output='sos')

    # Apply zero-phase filtering
    filtered_data = sosfiltfilt(sos, data)
    return filtered_data



def eda_signal_process_by_neurokit(eda_signal):
    # original_df = pd.read_csv(data_path)
    # print(f"Original DataFrame shape: {original_df.shape}")
    # first_di_position = (original_df[original_df.columns[7]] > 0).idxmax()
    # print(f"First digital input active position: {first_di_position}")
    # eda_signal_indices = original_df[first_di_position:][original_df.columns[2]] # 'Channel EDA - PPG  X  PPGED-R: 2868923 samples  2000.0 samples/sec  loaded: True'

    eda_signal,info = nk.eda_process(eda_signal,sampling_rate=2000)
    print(f'After Process EDA signal shape {eda_signal.shape}  \n all features are \n {eda_signal.columns}')
    data_range = eda_signal.max() - eda_signal.min()
    print(f'Data range is \n {data_range}\n')

    print(eda_signal.describe())
    print(f"EDA info SCR_Peaks: \n{ len(info['SCR_Peaks'])} \n scr-height \n{info['SCR_Height']}")
   # nk.eda_plot(eda_signal,info=info)
   # plt.show()
    EDAPlotCreator().create_plot_on_process_signal(eda_signal)



    # Create Boxplot graph
    cols_to_plot = ['EDA_Raw', 'EDA_Clean', 'EDA_Tonic', 'EDA_Phasic']
    plt.figure(figsize=[10,6])
    sns.boxplot(data=eda_signal[cols_to_plot]*100)
    plt.ylabel("Microsiemens")
    plt.xlabel('EDA Index')
   # plt.ylim(-15, 40)  # To Focus on the realistic physiological range (0-20 muS)
    #plt.show()

    # Phasic signal Key features Details
    phasic_signal = eda_signal["EDA_Phasic"]

    # Extract the peak-to-peak features, This returns a DataFrame where each row is one "spike" (SCR)
    scr_features: dict = nk.eda_findpeaks(phasic_signal, sampling_rate=2000)

    # 4. View the specific metrics for each spike
    #print(scr_features.keys())


def read_eda_raw_files_for_manual_processing_and_create_csv_file():
    output_directory = create_file_path('eda_manual_process_CSV')
    counter = 0
    for filename in os.listdir(directory_path):
        if filename.startswith('~$'):
            continue
        try:
            # counter += 1
            # if counter == 2:
            #     break

            full_path = os.path.join(directory_path, filename)
            original_df = pd.read_csv(full_path)
            features = original_df.columns
            print(f' file name {filename},  Before trim {original_df.shape}')
            first_posit_di_index = (original_df[features[7]] > 0).idxmax()
            first_posit_di_index -= 1 # just before the digital input activate
            # print( f"Manual Processing {filename}, Total Row {len(original_df)} Found ,DGIPT Index: {first_posit_dig_ipt_active}")
            original_df = original_df[first_posit_di_index:]
            print(f'DF Size after DI active {original_df.shape}')

            raw_eda_signal_from_active_di = original_df[features[2]].values
            #eda_signal_process_by_neurokit(raw_eda_signal_from_active_di)

            # mean_value = np.mean(raw_eda_signal_from_active_di)
            # emg_centered = raw_eda_signal_from_active_di - mean_value # remove DC Offset because signal oscillates around non-zero baseline

            print(f" First DI index: {first_posit_di_index}\n original file {len(original_df)} rows found \ndi index {len(raw_eda_signal_from_active_di)} rows found")



            fs = 2000
            # use low pass filter for better output
            eda_cleaned_signal = butter_lowpass_filter(raw_eda_signal_from_active_di,5,fs)
            window = fs * 4

            # Use a large median filter to completely remove the sharp phasic spikes,It is a non-linear smoothing filter that replaces each pixel (or data point) with the median(Middle) value of its neighboring points within a defined window (kernel).
            # coarse_baseline = ndimage.median_filter(eda_cleaned_signal, size=int(4 * fs))
            # #  an ultra-low pass filter (cut-off at 0.05 Hz instead of 5 Hz)
            # # This only allows changes that happen slower than every 20 seconds to pass through
            # b, a = butter(2, 0.05, btype='low', fs=fs)
            # tonic_signal = filtfilt(b, a, coarse_baseline)

            # Estimate the Tonic Signal (SCL), this linear filter that replaces each data point with the average (mean) value of its neighboring points within a 1D window.
            tonic_signal = uniform_filter1d(
                eda_cleaned_signal,
                size=window
            )
            # Force the tonic baseline to stay strictly positive by offsetting any filter errors
            if np.min(tonic_signal) <= 0:
                # Shift the signal up so the lowest point is exactly 0 (or a small baseline like 0.1)
                tonic_signal = tonic_signal - np.min(tonic_signal) + 0.1
            print(f'tonic data {len(tonic_signal)}')

            # Obtain the Phasic Signal
            phasic_signal = eda_cleaned_signal - tonic_signal
            # Clip the phasic signal at 0 for cleaner peak analysis
            phasic_signal = np.clip(phasic_signal, a_min=0, a_max=None)
            print(f'phasic data {len(phasic_signal)}')

            # threshold calculation
            baseline = np.mean(phasic_signal)
            std = np.std(phasic_signal)
            threshold =  baseline + 2 * std

            # Event Detection
            emg_activity = phasic_signal > threshold
            onsets = np.where((emg_activity[:-1] == 0) & (emg_activity[1:] == 1))[0] + 1
            onsets_activity = np.zeros(len(phasic_signal), dtype=int)
            onsets_activity[onsets] = 1  # set 1 that onsets array contains index

            # emg_activity[:-1]: This takes the entire array except the last element. Think of this as the "Current State" (t).
            # emg_activity[1:]: This takes the entire array except the first element. This shifts the whole signal left by exactly one sample. Think of this as the "Next State" (t+1).
            # {Current State} == 0 && {Next State} == 1
            offsets = np.where(
                (emg_activity[:-1] == 1) &
                (emg_activity[1:] == 0)
            )[0]
            offsets_activity = np.zeros(len(phasic_signal), dtype=int)
            offsets_activity[offsets] = 1

            # Find SCR Peaks,The highest point of the SCR response.
            scr_peaks,properties = find_peaks(phasic_signal,height= threshold,distance=fs)
            # properties contain list of features like peak_heights that contains every pick max amplitude
            print(f'scr peaks {len(scr_peaks)}\n and onset {len(onsets)} offset {len(offsets)} \nproperties length {len(properties['peak_heights'])}')

            # eda_decomposed = nk.eda_phasic(eda_cleaned_signal, sampling_rate=2000, method='cvxeda')
            # tonic_signal = eda_decomposed['EDA_Tonic'].values
            # phasic_signal = eda_decomposed['EDA_Phasic'].values
            eda_signal = pd.DataFrame({
                "EDA_Raw": raw_eda_signal_from_active_di,
                "EDA_Clean":eda_cleaned_signal,
                'EDA_Tonic': tonic_signal,
                "EDA_Phasic":  phasic_signal,
                "SCR_Onsets":onsets_activity,
                "SCR_Offsets":offsets_activity,
                'digital_input_1' : original_df[features[7]],
                'digital_input_2': original_df[features[8]],
                'digital_input_3': original_df[features[9]],
                'digital_input_4': original_df[features[10]],
            })
            EDAPlotCreator().create_single_event_plot(onsets,offsets,eda_signal)
           # EDAPlotCreator().crea(onsets, offsets, eda_signal, start=0, n_events=5)
             #(onsets,offsets,eda_signal))


            new_path = os.path.join(output_directory,filename)

            # merge features
            #merged_df = eda_signal.join(original_df[list(rename_map.keys())].rename(columns=rename_map))
            eda_signal.to_csv(new_path, index=False)

        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        except Exception as e:
            print(f"❓ Other Error on {filename}: {e}")

def extract_eda_features(segment,
                         onsets,
                         offsets,
                         fs):
    mean_phasic = np.mean(segment)
    std_phasic = np.std(segment)
    max_phasic = np.max(segment)
    min_phasic = np.min(segment)
    rms = np.sqrt(np.mean(segment ** 2))
    median = np.median(segment)
    auc = np.trapezoid(segment)
    energy = np.sum(segment ** 2)
    peaks, properties = find_peaks(
        segment,
        height=np.mean(segment) + 2 * np.std(segment)
    )
    print(f'segment len {len(segment)}\nproperties length {properties["peak_heights"]}')
    scr_count = len(peaks)
    scr_height_mean = np.mean(
        properties["peak_heights"]
    )
    scr_height_max = np.max(
        properties["peak_heights"]
    )
    duration = len(segment) / fs
    onset_count = np.sum(onsets)
    scr_rate = scr_count / duration
    offset_count = np.sum(offsets)

    durations = (np.array(offsets) - np.array(onsets)) / fs
    #rise_times = peaks - onsets
   # mean_rise = np.mean(rise_times)

    mean_duration = np.mean(durations)
    return {
        "Mean": mean_phasic,
        "STD": std_phasic,
        "RMS": rms,
        "AUC": auc,
        "Energy": energy,
        "SCR_Count": scr_count,
        "SCR_Rate": scr_rate,
        "Mean_Height": scr_height_mean,
        "Max_Height": scr_height_max,
        "Mean_Duration": mean_duration,
       # "Mean_RiseTime": mean_rise,
        "Onsets": onset_count,
        "Offsets": offset_count
    }
def features_extraction_from_eda_process_file():
    files_directory ="D:\\My_Work\\SBI_work\\eda_manual_process_CSV"
    new_features = []
    for filename in os.listdir(files_directory):
        eda_signal = pd.read_csv(os.path.join(files_directory,filename))
        di_1_active = (eda_signal['digital_input_1'] > 0).idxmax() # max value index number of digital input 1

        print(f"file name {filename} DI index: {di_1_active} ")
        counter = 1
        while counter <= 18:
            if len(eda_signal) < di_1_active:
                break
            di_2_active = (eda_signal[di_1_active:]['digital_input_2'] > 0).idxmax() # digital input 2
            di_3_active = (eda_signal[di_2_active:]['digital_input_3'] > 0).idxmax() # digital input 3
            eda_segment = eda_signal['EDA_Phasic'][di_1_active:di_3_active-1]
            events_segment = eda_signal[di_1_active:di_3_active-1]
            event_start_indices = events_segment[events_segment['SCR_Onsets'] == 1].index.values
            event_end_indices = events_segment[events_segment['SCR_Offsets'] == 1].index.values
            min_events = min(
                len(event_start_indices),
                len(event_end_indices)
            )

            event_start_indices = event_start_indices[:min_events]
            event_end_indices = event_end_indices[:min_events]
            print(f'ofset value {event_end_indices - event_start_indices}')
            if len(eda_segment) != 0:
                neg_neg = extract_eda_features( segment=eda_segment,onsets= event_start_indices,offsets= event_end_indices,fs=2000)
                new_features.append(neg_neg)

            di_1_active = di_3_active
            di_4_active = (eda_signal['digital_input_4'][di_3_active:] > 0).idxmax()
            eda_segment = eda_signal['EDA_Phasic'][di_1_active:di_4_active + 5*2000]
            onset_segment = eda_signal['SCR_Onsets'][di_1_active:di_4_active + 5*2000]
            offset_segment = eda_signal['SCR_Offsets'][di_1_active:di_4_active + 5*2000]

            if len(eda_segment) != 0:
                neg_pos_or_neu = extract_eda_features(segment=eda_segment, onsets=onset_segment, offsets=offset_segment, fs=2000)
                new_features.append(neg_pos_or_neu)
            di_1_active = di_4_active + 5*2000 # 5 seconds after digital input 4 activated
            # event_start_indices = eda_signal[eda_signal['SCR_Onsets'] == 1].index.values
            # event_end_indices = eda_signal[eda_signal['SCR_Offsets'] == 1].index.values
            # #print(f" event number: {len(event_start_indices)} Indices with value 1: {event_end_indices - event_start_indices}")
            # EDAPlotCreator().create_phasic_signal_plot(eda_signal)
            counter += 1
            print(f'running... {counter}')
        #print(new_features[0])
    feature_df = pd.DataFrame(new_features)
    output_directory = create_file_path('eda_features')
    feature_df.to_csv(os.path.join(output_directory,'final_features.csv'), index=False)
    print(feature_df.head())









def eda_program_starting_point():
    print(f'EDA Data Analysis Started')
    #
    read_eda_raw_files_for_manual_processing_and_create_csv_file()
    #features_extraction_from_eda_process_file()
    print('EDA Data Analysis Finished')



