import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk
from neurokit2 import emg_amplitude
from scipy.signal import butter, filtfilt
from pathlib import Path
from plot_creator import PlotCreator # plot creation custom methods here


directory_path = "D:\\My_Work\\SBI_work\\CSV"
plot_base_path = "D:\\My_Work\\SBI_work\\CSV\\plts"
base_path = "D:\\My_Work\\SBI_work"
digital_input_0 = "Channel Digital (STP Input 0): 2768429 samples  2000.0 samples/sec  loaded: True"

def create_file_path(new_directory_name):
    new_path = os.path.join(base_path, new_directory_name)
    if not os.path.exists(new_path):
        Path(new_path).mkdir(parents=True, exist_ok=True)
    return new_path

def apply_low_pass_filter(emg_rectified):
    # Sampling rate
    fs = 2000
    # Cutoff frequency
    cutoff = 10
    # Normalize cutoff
    normalized_cutoff = cutoff / (fs / 2)
    # Create Butterworth filter
    b, a = butter(
        N=4,  # filter order
        Wn=normalized_cutoff,
        btype='low')

    # Apply filter
    emg_filtered = filtfilt(b, a, emg_rectified)
    return emg_filtered

def apply_bandpass_filter(emg_centered):
    sampling_rate = 2000
    nyquist = sampling_rate * 0.5
    low_band_cut = 20.0 / nyquist
    high_band_cut = 450.0 / nyquist

    b, a = butter(N=4, Wn=[low_band_cut, high_band_cut],
                  btype='band')  # Bandpass filter that taken only between lower and upper range signal

    return filtfilt(b, a, emg_centered)


def read_files_neurokit_process_emg_signal_and_create_csv_file():
    output_directory = create_file_path('process_CSV')
    for filename in os.listdir(directory_path):
        if filename.startswith('~$'):
            continue
        try:

            full_path = os.path.join(directory_path, filename)
            original_df = pd.read_csv(full_path)
            features = original_df.columns
            first_posit_dig_ipt_active = (original_df[features[7]] > 0).idxmax()
            print(f"Neurokit Processing {filename}, Total Row {len(original_df)} Found ,DGIPT Index: {first_posit_dig_ipt_active}")
            original_df = original_df[first_posit_dig_ipt_active-5:] # truncate all signals before 0.5 second of digital_input_0 activated

            emg_signal, info = nk.emg_process(original_df[features[3]], sampling_rate=2000)


            rename_map = {
                features[7]: 'digital_input_1',
                features[8]: 'digital_input_2',
                features[9]: 'digital_input_3',
                features[10]: 'digital_input_4',
            }
            # merge features
            merged_df = emg_signal.join(original_df[list(rename_map.keys())].rename(columns=rename_map))

            # file_name = filename[:-3]+"_process.csv"
            new_path = os.path.join(output_directory, filename)
            merged_df.to_csv(new_path, index=False)
            print(f"Neurokit Processing {filename}, DGIPT Index: {first_posit_dig_ipt_active} Total Activity Count {(emg_signal["EMG_Activity"]).sum()}, EMG_Onsets: {len(info["EMG_Onsets"])} , EMG_Offsets: {len(info["EMG_Offsets"])} found")

        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        except Exception as e:
            print(f"❓ Other Error on {filename}: {e}")


def read_files_and_manual_processing_emg_signal_and_create_csv_file():
    output_directory = create_file_path('manual_process_CSV')
    for filename in os.listdir(directory_path):
        if filename.startswith('~$'):
            continue
        try:

            full_path = os.path.join(directory_path, filename)
            original_df = pd.read_csv(full_path)
            features = original_df.columns
            first_posit_dig_ipt_active = (original_df[features[7]] > 0).idxmax()
            print( f"Manual Processing {filename}, Total Row {len(original_df)} Found ,DGIPT Index: {first_posit_dig_ipt_active}")
            original_df = original_df[first_posit_dig_ipt_active-5:]

            raw_emg = original_df[features[3]].values
            mean_value = np.mean(raw_emg)
            emg_centered = raw_emg - mean_value # remove DC Offset because signal oscillates around non-zero baseline
           # print(f"original file {len(original_df)} rows found \nemg_centered {len(emg_centered)} rows found")

            # use  bandpass filter or lowpass filter
            emg_filtered = apply_bandpass_filter(emg_centered)
            # Lowpass Filter (Better) for smoothing peak
            #emg_filtered = apply_low_pass_filter(emg_centered)

            emg_rectified = np.abs(emg_filtered)
            # avg sliding window for better peak
            window = 100
            emg_amplitude = np.convolve(
                emg_rectified,
                np.ones(window) / window,
                mode='same'
            )

            # threshhold calculation
            baseline = np.mean(emg_amplitude)
            std = np.std(emg_amplitude)
            threshold =  baseline + 2 * std
            # Event Detection
            emg_activity = emg_amplitude > threshold
            onsets = np.where((emg_activity[:-1] == 0) & (emg_activity[1:] == 1))[0]+1
            onsets_activity = np.zeros(len(emg_rectified), dtype=int)
            onsets_activity[onsets] = 1 # set 1 that onsets array contains index

            # emg_activity[:-1]: This takes the entire array except the last element. Think of this as the "Current State" (t).
            # emg_activity[1:]: This takes the entire array except the first element. This shifts the whole signal left by exactly one sample. Think of this as the "Next State" (t+1).
            # {Current State} == 0 && {Next State} == 1
            offsets = np.where(
                (emg_activity[:-1] == 1) &
                (emg_activity[1:] == 0)
            )[0]
            offsets_activity = np.zeros(len(emg_rectified), dtype=int)
            offsets_activity[offsets] = 1


            emg_signal = pd.DataFrame({
                "EMG_Raw": raw_emg,
                "EMG_Clean":emg_filtered,
                "EMG_Amplitude": emg_amplitude,
                "EMG_Activity":  emg_activity.astype(int),
                "EMG_Onsets":onsets_activity,
                "EMG_Offsets":offsets_activity,
            })
            new_path = os.path.join(output_directory,filename)

            rename_map = {
                features[7]: 'digital_input_1',
                features[8]: 'digital_input_2',
                features[9]: 'digital_input_3',
                features[10]: 'digital_input_4',
            }
            # merge features
            merged_df = emg_signal.join(original_df[list(rename_map.keys())].rename(columns=rename_map))
            merged_df.to_csv(new_path, index=False)
            total_event = np.where((merged_df["EMG_Activity"][:-1] == 0) & (merged_df["EMG_Activity"][1:] == 1))[0]
            print(f"manual Processing {filename}, EMG_Activity Count: {(emg_signal["EMG_Activity"].sum())}, total event {total_event} ,Onsets {len(onsets)} , Offset {len(offsets)} rows, Mean:{mean_value}, Std:{std}")
           # find_duration_and_count_event(merged_df,"")
        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        except Exception as e:
            print(f"❓ Other Error on {filename}: {e}")

def read_all_emg_signal_processed_files(file_path):

    plots_1avg = create_file_path("2mp_plots_1avg")
    plots_0_2avg = create_file_path("plots_0_2avg")
    plots_2_2avg = create_file_path("2mp_plots_2_2avg")
    line_plots = create_file_path("line_plots")
    final_features = create_file_path("final_features")
    for filename in os.listdir(file_path):
        if filename.startswith('~$'):
            continue
        try:
            emg_signal_df = pd.read_csv(os.path.join(file_path, filename))
            #print(f"Processing {filename}, features length: {len(emg_signal_df.columns)},  EMG_Activity: {(emg_signal_df["EMG_Activity"].sum())} rows found")
            file_name = f"{filename}.png"
            print(file_name)

            #create_1avg_scaling_plot(emg_signal_df,os.path.join(plots_1avg,file_name))
            create_0_2_avg_scaling_plot(emg_signal_df, os.path.join(plots_0_2avg,file_name))

           # create_2_2_avg_scaling_plot(emg_signal_df, os.path.join(plots_2_2avg, file_name))
           # create_line_plot(emg_signal_df,os.path.join(line_plots, file_name))
          #  find_duration_and_count_event(emg_signal_df,os.path.join(final_features, filename))

        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        except Exception as e:
            print(f"❓ Other Error on {filename}: {e}")

def read_created_features_files_and_draw_plot(file_directory):
    plot_output_path = create_file_path("features_plots")
    for file_name in os.listdir(file_directory):
        if file_name.startswith('~$'):
            continue
        try:
            features_df = pd.read_csv(os.path.join(file_directory, file_name))
            file_name = f"{file_name}.png"
            print(f"Processed - {file_name}")

            features = features_df.columns
            transition_01_duration = features_df[features[1]]
            transition_12_duration = features_df[features[3]]
            x_axis = transition_01_duration + transition_12_duration.values

            transition_23_duration = features_df[features[5]]
            transition_30_duration = features_df[features[7]]
            y_axis = transition_23_duration + transition_30_duration.values
            print(f"x value\n {x_axis.tolist()}\nY axis\n {y_axis.tolist()}")
           # PlotCreator().create_moving_average_plot_on_features_data(x_axis, y_axis, os.path.join(plot_output_path, file_name))
           # PlotCreator().create_ploynomial_reg_plot_on_features_data(x_axis, y_axis, os.path.join(plot_output_path, file_name))
            PlotCreator().create_bar_plot_on_features_data(x_axis, y_axis, os.path.join(plot_output_path, file_name))



        except PermissionError:
            print(f"Permission Denied {file_name} (Is it open elsewhere?)")
        except Exception as e:
            print(f"Other error on {file_name}: {e}")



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
    plt.close()


def create_1avg_scaling_plot(emg_signal,save_path):
    features = emg_signal.columns
    f_index = 6  # digital input-1 index
    firstPos =  (emg_signal[features[f_index]] > 0).idxmax()
    emg_signal['EMG_Amplitude'] = np.square(emg_signal['EMG_Amplitude'][firstPos:]) # squaring the value to optimize noise lable

    mean_value = emg_signal['EMG_Amplitude'][firstPos:].mean()
    std  = np.std(emg_signal['EMG_Amplitude'][firstPos:])
    print(f'Mean value: {mean_value}')
    threshold_line = mean_value + mean_value/4
    noise_label = mean_value - mean_value/4
    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] > threshold_line, threshold_line)

    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] < noise_label , 0)

    m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
    plt.figure(figsize=(12, 4))
    plt.plot(m * 0.1 * emg_signal[features[f_index]][firstPos:] -m,label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+1]][firstPos:] -m ,label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+2]][firstPos:] -m ,label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+3]][firstPos:] -m ,label='DI0')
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
    f_index = 6 # digital input-1 index, for process using library it should be 6
    firstPos = (emg_signal[features[f_index]] > 0).idxmax()
    emg_signal['EMG_Amplitude'] = np.square(emg_signal['EMG_Amplitude'][firstPos:]) # squaring the value to optimize noise lable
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
    plt.plot(m * 0.1 * emg_signal[features[f_index+1]][firstPos:] - m, label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+2]][firstPos:] - m, label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+3]][firstPos:] - m, label='DI0')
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


def create_2_2_avg_scaling_plot(emg_signal,save_path):
    features = emg_signal.columns

    f_index = 6 # digital input-1 index
    firstPos =  (emg_signal[features[f_index]] > 0).idxmax()
    emg_signal['EMG_Amplitude'] = np.square(emg_signal['EMG_Amplitude'][firstPos:]) # squaring the value to optimize noise label
    mean_value = emg_signal['EMG_Amplitude'][firstPos:].mean()

    threshold_line =  mean_value *2
    noise_label = -1*mean_value *2
    print(f'threshold value {threshold_line}, Mean value: {mean_value} , Noise Label: {noise_label}')
    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] >= threshold_line, threshold_line)

    emg_signal['EMG_Amplitude'] = emg_signal['EMG_Amplitude'].mask(emg_signal['EMG_Amplitude'] <= noise_label , noise_label)

    m = 0.2 * max(emg_signal['EMG_Amplitude'][firstPos:])
    plt.figure(figsize=(12, 4))
    plt.plot(m * 0.1 * emg_signal[features[f_index]][firstPos:] -m,label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+1]][firstPos:] -m ,label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+2]][firstPos:] -m ,label='DI0')
    plt.plot(m * 0.1 * emg_signal[features[f_index+3]][firstPos:] -m ,label='DI0')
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



def create_line_plot(emg_signal,save_path):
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
    plt.plot(emg_signal['EMG_Activity'][firstPos: firstPos+100000],linestyle='-', label='Smoothed EMG')


    plt.title("EMG Signal with Digital Input")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")
    plt.legend(loc='upper right')
    plt.savefig(save_path)
    plt.close()



def calculate_segment(firstPos, lastPos, emg_signal, transition):
    features = emg_signal.columns
    activity = emg_signal[firstPos:lastPos][features[3]].values  # EMG_Activity

    # 1. Detect transitions (0 to 1 for starts, 1 to 0 for ends)
    start_indices = np.where((activity[:-1] == 0) & (activity[1:] == 1))[0] + 2
    end_indices = np.where((activity[:-1] == 1) & (activity[1:] == 0))[0] + 2

    if len(activity) == 0:
        return 0,0
    # boundary conditions (if the activity starts or ends on a 1)
    if activity[0] == 1:
        start_indices = np.insert(start_indices, 0, 0)
    if activity[-1] == 1:
        end_indices = np.append(end_indices, len(activity) - 1)

    # 3. Total number of event blocks found
    total_blocks = len(start_indices)
    print(f"Total number of active blocks of transition {transition} from {firstPos} to {lastPos} (blocks of 1s): {total_blocks}")
    if total_blocks == 0:
        return 0,0

    # 4. Calculate the count of 1s inside each individual block
    total_duration = 0
    for i, (start, end) in enumerate(zip(start_indices, end_indices)):
        count_of_ones = (end - start) + 1
        start_time = emg_signal.index[start + firstPos]
        end_time = emg_signal.index[end + firstPos]
        total_duration += (end_time - start_time)

    #     print(f"Block {i + 1}:")
    #     print(f"  - Index Time: {start_time}ms to {end_time}ms)")
    #     print(f"  - Count of '1's in this block: {count_of_ones} samples")
    #     print(f"  - Total Duration: {(end_time - start_time)} ms")
    #     print(f"-----------------------------------------------------------\n")
    # print("=====================================\n\n")

    # Return as a tuple (duration, events) - consistent order
    return float(total_duration), int(total_blocks)


def find_duration_and_count_event(emg_signal, save_path):
    print(  f"Feature Processing   EMG_Activity: {(emg_signal["EMG_Activity"].sum())} rows found")
    features = emg_signal.columns
    counter = 1
    firstPos = (emg_signal[features[6]] > 0).idxmax()
    new_features = ['Script', 'duration_01', 'events_01', 'duration_12', 'events_12', 'duration_23', 'events_23', 'duration_30', 'events_30']
    final_df = pd.DataFrame(data=[], columns=new_features)
    while(counter <= 18):
        # Create a dictionary to store all results
        results = {"Script": f"{counter}"}

        # Transition 01
        lastPos = (emg_signal[firstPos:][features[7]] > 0).idxmax()
        firstPos += 2

        duration_01, events_01 = calculate_segment(firstPos, lastPos - 1, emg_signal, transition="01")
        results["duration_01"] = duration_01
        results["events_01"] = events_01

        # Transition 12
        firstPos = lastPos
        lastPos = (emg_signal[firstPos:][features[8]] > 0).idxmax()

        duration_12, events_12 = calculate_segment(firstPos, lastPos - 1, emg_signal, transition="12")
        results["duration_12"] = duration_12
        results["events_12"] = events_12

        # Transition 23
        firstPos = lastPos
        lastPos = (emg_signal[firstPos:][features[9]] > 0).idxmax()

        duration_23, events_23 = calculate_segment(firstPos, lastPos - 1, emg_signal, transition="23")
        results["duration_23"] = duration_23
        results["events_23"] = events_23

        # Transition 30
        firstPos = lastPos + 1
        lastPos = (emg_signal[firstPos:][features[6]] > 0).idxmax()

        duration_30, events_30 = calculate_segment(firstPos, lastPos - 1, emg_signal, transition="30")
        firstPos = lastPos + 1
        results["duration_30"] = duration_30
        results["events_30"] = events_30

        # Create DataFrame from the dictionary (this creates 1 row with all columns)
        df = pd.DataFrame([results])
        #print(df)
        # df.to_csv(save_path, index=False)
        final_df =pd.concat([final_df, df], axis=0)
        #final_df.loc[counter-1] = df
        counter = counter + 1
    final_df.to_csv(save_path, index=False)
    #print(f"final dataframe\n{final_df}")

# if __name__ == '__main__':
#     print("I am Running Now")
#     plt.close('all')
#    # read_all_emg_signal_processed_files("D:\\My_Work\\SBI_work\\manual_process_CSV") # manual_process_CSV
#     read_created_features_files_and_draw_plot("D:\\My_Work\\SBI_work\\man_final_features")
#     print("Finished")





