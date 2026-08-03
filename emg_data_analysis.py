import os
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import neurokit2 as nk
from neurokit2 import emg_amplitude
from numpy.matlib import empty
from scipy.signal import butter, filtfilt
from pathlib import Path
from plot_creator import PlotCreator # plot creation custom methods here
from model_trainer import  EMGSignalModel

directory_path = "D:\\My_Work\\SBI_work\\CSV"
plot_base_path = "D:\\My_Work\\SBI_work\\CSV\\plts"
base_path = "D:\\My_Work\\SBI_work"
digital_input_0 = "Channel Digital (STP Input 0): 2768429 samples  2000.0 samples/sec  loaded: True"
new_features = ['Script', 'script_A_duration', 'script_A_events', 'script_B_duration','script_A_mean_amp','script_A_mbdur','script_A_mbden','script_A_rmssd','script_A_rms','script_B_events','tran_A','tran_B','script_B_mean_amp','script_B_mbdur','script_B_mbden','script_B_rmssd','script_B_rms']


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
    gz_files = [f for f in os.listdir(directory_path) if f.endswith('.gz')]
    for filename in gz_files:
        if filename.startswith('~$'):
            continue
        try:

            # full_path = os.path.join(directory_path, filename)
            # original_df = pd.read_csv(full_path)
            file_path = os.path.join(directory_path, filename)
            print(f"\nProcessing: {filename}")
            filename = filename.replace('.gz', '')
            # pandas can read gzip files directly
            original_df = pd.read_csv(file_path, compression='gzip')
            features = original_df.columns
            first_posit_dig_ipt_active = (original_df[features[7]] > 0).idxmax()
            print( f"Manual Processing {filename}, Total Row {len(original_df)} Found ,DGIPT Index: {first_posit_dig_ipt_active}")
            original_df = original_df[first_posit_dig_ipt_active-5:]

            raw_emg = original_df[features[3]].values
            mean_value = np.mean(raw_emg)
            emg_centered = raw_emg - mean_value # EMG signal is an alternating current (AC) type wave, remove DC Offset because signal oscillates around non-zero baseline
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


    # read transition file
    csv_output_path = "D:\\My_Work\\SBI_work\\sc.csv"
    transition_df =pd.read_csv(csv_output_path,sep=';' ) # read semicolon separated csv value
    print(f"Transition Dataframe: {transition_df.columns} ")

    for filename in os.listdir(file_path):
        if filename.startswith('~$'):
            continue
        try:
            print(f"Processing {filename}")

            emg_signal_df = pd.read_csv(os.path.join(file_path, filename))
            print(f"Processing {filename}, features length: {len(emg_signal_df.columns)},  EMG_Activity: {(emg_signal_df["EMG_Activity"].sum())} rows found")
            file_name = f"{filename}.png"
           # print(file_name)
            find_dg_input_pair_duration_and_count_event(emg_signal_df,os.path.join(final_features, filename),transition_df)


        except PermissionError:
            print(f"❌ Permission Denied: {filename} (Is it open elsewhere?)")
        # except Exception as e:
        #     print(f"❓ Other Error on {filename}: {e}")

def read_created_features_files_and_draw_plot(file_directory):
    plot_output_path = create_file_path("features_plots")

    for file_name in os.listdir(file_directory):
        if file_name.startswith('~$'):
            continue
        try:
            transition_df = pd.read_csv(os.path.join(file_directory, file_name))

            file_name = f"{file_name}.png"
            print(f"Processed - {file_name}")
            x_axis = transition_df['tran_A'].values
            y_axis = transition_df['tran_B'].values
            print(f"x value\n {x_axis.tolist()}\nY axis\n {y_axis.tolist()}")
           # PlotCreator().create_moving_average_plot_on_features_data(x_axis, y_axis, os.path.join(plot_output_path, file_name))
           # PlotCreator().create_ploynomial_reg_plot_on_features_data(x_axis, y_axis, os.path.join(plot_output_path, file_name))
           # PlotCreator().create_bar_plot_on_features_data(x_axis, y_axis, os.path.join(plot_output_path, file_name))

            # create_1avg_scaling_plot(emg_signal_df,os.path.join(plots_1avg,file_name))
            # create_0_2_avg_scaling_plot(emg_signal_df, os.path.join(plots_0_2avg,file_name))

            # create_2_2_avg_scaling_plot(emg_signal_df, os.path.join(plots_2_2avg, file_name))
            # create_line_plot(emg_signal_df,os.path.join(line_plots, file_name))
        except PermissionError:
            print(f"Permission Denied {file_name} (Is it open elsewhere?)")
        except Exception as e:
            print(f"Other error on {file_name}: {e}")



def calculate_segment(firstPos, lastPos, emg_signal, transition):
    features = emg_signal.columns
    activity = emg_signal[firstPos:lastPos][features[3]].values  # EMG_Activity

    # 1. Detect transitions (0 to 1 for starts, 1 to 0 for ends)
    start_indices = np.where((activity[:-1] == 0) & (activity[1:] == 1))[0] + 2
    end_indices = np.where((activity[:-1] == 1) & (activity[1:] == 0))[0] + 2

    if len(activity) == 0:
        print(f'No Activity found1')
        return 0,0,0,0,0,0,0
    # boundary conditions (if the activity starts or ends on a 1)
    if activity[0] == 1:
        start_indices = np.insert(start_indices, 0, 0)
    if activity[-1] == 1:
        end_indices = np.append(end_indices, len(activity) - 1)

    # 3. Total number of event blocks found
    total_events = len(start_indices)
    #print(f"Total number of active blocks of transition {transition} from {firstPos} to {lastPos} (blocks of 1s): {total_blocks}")
    if total_events == 0:
        print(f'No Activity found2')
        return 0,0,0,0,0,0,0

    # 4. Calculate the count of 1s inside each individual block
    total_duration = 0
    total_amplitude = 0
    mean_amp=0
    rms = 0
    rmssd = 0
    mean_value = 0
    std_value = 0
    mean_burst_duration = 0
    burst_density = 0

    for i, (start, end) in enumerate(zip(start_indices, end_indices)):
        count_of_ones = (end - start) + 1
        start_time = emg_signal.index[start + firstPos]
        end_time = emg_signal.index[end + firstPos]
        total_duration += (end_time - start_time)
        #print(f'emg amplitude {start_time, end_time}')

        mean_amp += np.sum(emg_signal['EMG_Amplitude'][start_time:lastPos]) / (end_time - start_time)
        rms += np.sqrt(np.square(emg_signal['EMG_Amplitude'][start_time:end_time]).sum() * 1 / (end_time - start_time))
        mean_burst_duration += total_duration / total_events  # Mean Burst Duration
        burst_density += total_events / total_duration

        sum_of_diff_squared = np.sum(np.diff(emg_signal['EMG_Amplitude'][start_time:end_time]) ** 2)
        rmssd += np.sqrt(sum_of_diff_squared * 1 / (end_time - start_time))


    #     print(f"Block {i + 1}:")
    #     print(f"  - Index Time: {start_time}ms to {end_time}ms)")
    #     print(f"  - Count of '1's in this block: {count_of_ones} samples")
    #     print(f"  - Total Duration: {(end_time - start_time)} ms")
    #     print(f"-----------------------------------------------------------\n")
    # mean_amp =np.sum(emg_signal['EMG_Amplitude'][firstPos:lastPos])/(lastPos - firstPos)
    # rms = np.sqrt(np.square(emg_signal['EMG_Amplitude'][firstPos:lastPos]).sum() * 1/(lastPos - firstPos))
    # sum_of_diff_squared  = np.sum(np.diff(emg_signal['EMG_Amplitude'][firstPos:lastPos])**2)
    # rmssd = np.sqrt(sum_of_diff_squared*1 / (lastPos - firstPos))
    # mean_burst_duration = total_duration/total_blocks # Mean Burst Duration
    # burst_density = total_blocks/total_duration
    print(f"===============RMS====================== {rms}")
    print(f"===============mean_amp====================== {mean_amp}")
    print(f"===============mean_burst_duration====================== {mean_burst_duration}")
    print(f"===============burst_density====================== {burst_density}")
    print(f"===============RMSSD====================== {rmssd}")
    print(f"===============total_events====================== {total_events} ")
    print(f"===============total_duration====================== {total_duration}\n\n")

    # Return as a tuple (duration, events) - consistent order
    return float(total_duration), int(total_events),float(mean_amp),float(mean_burst_duration),float(burst_density),rmssd,rms


def find_dg_input_pair_duration_and_count_event(emg_signal, save_path,transition_df):

    features = emg_signal.columns
    transition_df_features = transition_df.columns
    # 1. Pre-fetch columns to avoid repeated index lookups
    feat_6, feat_7, feat_8, feat_9 = features[6], features[7], features[8], features[9]

    # 2. Pre-calculate ALL indices where digital inputs go high (> 0) across the entire file
    # This completely replaces the slow `emg_signal[firstPos:][...].idxmax()` calls inside the loop.
    idx_feat_6 = emg_signal.index[emg_signal[feat_6] > 0].tolist() # make list of all active index number
    idx_feat_7 = emg_signal.index[emg_signal[feat_7] > 0].tolist()
    idx_feat_8 = emg_signal.index[emg_signal[feat_8] > 0].tolist()
    idx_feat_9 = emg_signal.index[emg_signal[feat_9] > 0].tolist()


    # Find initial firstPos DIGITAL MARKER or first index of emg_signal
    firstPos = idx_feat_6[0] if idx_feat_6 else emg_signal.index[0]  # first occurrence of the value 1

    # Pre-extract transition labels array to avoid not found
    has_transition_data = not transition_df.empty
    if has_transition_data:
        # Extra all rows first 3 character of transition value
        tran_B_labels = transition_df[transition_df_features[1]].astype(str).str[:3].values
        max_transition_rows = len(tran_B_labels)

    # python list to collect dictionary records
    results_list = []

    print(f"Feature Processing   EMG_Activity: {emg_signal['EMG_Activity'].sum()} rows found\n{save_path}")
    file_name = save_path.split("\\")[-1]
    print(f"file_name_: {file_name}")
    file_name_prefix = file_name.split("_")[0]

    # Filter transition data once outside the loop
    transition_df = transition_df[transition_df[transition_df_features[0]] == file_name_prefix]
    print(f"Transition DataFrame found: {transition_df.shape}")

    # Pre-calculate constant sampling window (5 seconds * 2000 Hz = 10000 steps)
    WINDOW_5S = 5 * 2000

    index = 0
    for counter in range(1, 19):
        results = {"Script": f"{counter}"}

        # --- digital input 0 -> 01 and digital input 01 -> Transition 12 ---
        # Find the next index in feat_7 that appears after firstPos
        lastPos = next((idx for idx in idx_feat_7 if idx >= firstPos), firstPos)
        results["script_A_duration"], results["script_A_events"],results["script_A_mean_amp"],results["script_A_mbdur"],results["script_A_mbden"],results["script_A_rmssd"],results["script_A_rms"] = calculate_segment(firstPos, lastPos + WINDOW_5S,
                                                                                     emg_signal, transition="12")
        #print(f'Index :{firstPos} - {lastPos}')
        # --- Transition 23 (dg input 2) ---
        firstPos = next((idx for idx in idx_feat_8 if idx >= lastPos), lastPos)
        # --- Transition 30 ---
        lastPos = next((idx for idx in idx_feat_9 if idx >= firstPos), firstPos)
        results["script_B_duration"], results["script_B_events"],results["script_B_mean_amp"],results["script_B_mbdur"],results["script_B_mbden"],results["script_B_rmssd"],results["script_B_rms"] = calculate_segment(firstPos, lastPos + WINDOW_5S,
                                                                                     emg_signal, transition="23")
        #print(f'Index :{firstPos} - {lastPos}\n\n')
        # --- Transition 30 ---
        # firstPos = (emg_signal[lastPos + WINDOW_5S:][feat_6] > 0).idxmax() # before the next digital input 3
        firstPos = next((idx for idx in idx_feat_6 if idx >= (lastPos + WINDOW_5S)), lastPos + WINDOW_5S)
        # Fast assignment using pre-extracted NumPy array bounds
        if has_transition_data and index < max_transition_rows:
            results['tran_A'] = "neg"
            results['tran_B'] = tran_B_labels[index]
            index += 1

        results_list.append(results)

    # 5. Build the final DataFrame instantly in one single pass from the list of dicts
    final_df = pd.DataFrame(results_list, columns=new_features)
    final_df.to_csv(save_path, index=False)
   # aggregate_by_transition(final_df)
    return



    features = emg_signal.columns
    counter = 1
    firstPos = (emg_signal[features[6]] > 0).idxmax()

    final_df = pd.DataFrame(data=[], columns=new_features)
    # transition_file_path = "D:\\My_Work\\SBI_work\\RF_final_Prepost_Pre.xls"
    print(f"Feature Processing   EMG_Activity: {(emg_signal["EMG_Activity"].sum())} rows found\n{save_path}")

    file_name = save_path.split("\\")[-1]
    print(f"file_name_: {file_name}")
    file_name_prefix = file_name.split("_")[0]

    transition_df_features = transition_df.columns # features are # Proband,
    transition_df = transition_df[transition_df[transition_df_features[0]] == file_name_prefix]
    print(f"Transition DataFrame found: {transition_df.shape}")

    index = 0
    while(counter <= 18):
        # Create a dictionary to store all results
        results = {"Script": f"{counter}"}

        # digital input 0 (blue), Transition 01
        lastPos = (emg_signal[firstPos:][features[7]] > 0).idxmax() # before the next digital input 1
        firstPos += 2
        duration_01, events_01,_,_,_ = calculate_segment(firstPos, lastPos - 1, emg_signal, transition="01")

        # digital input 1(orange) Transition 12
        firstPos = lastPos
        lastPos = (emg_signal[firstPos:][features[8]] > 0).idxmax()  # before the next digital input 2

        duration_12, events_12,_,_,_ = calculate_segment(firstPos, firstPos+5*2000, emg_signal, transition="12") # first 5 second after digital input
        results["script_A_duration"] = duration_01 + duration_12
        results["script_A_events"] = events_01 + events_12

        # Transition 23
        firstPos = lastPos
        lastPos = (emg_signal[firstPos:][features[9]] > 0).idxmax() # before the next digital input 3

        duration_23, events_23,_,_,_ = calculate_segment(firstPos, lastPos - 1, emg_signal, transition="23")


        # Transition 30
        firstPos = lastPos + 1
        lastPos = (emg_signal[firstPos:][features[6]] > 0).idxmax() # before the next segment digital input 0

        duration_30, events_30,_,_,_ = calculate_segment(firstPos, firstPos + 5*2000, emg_signal, transition="30")
        firstPos = lastPos + 1
        results["script_B_duration"] = duration_23 + duration_30
        results["script_B_events"] =  events_23 + events_30
        if transition_df.empty is False and index < transition_df.shape[0] :
            # P03 data is missing
            #print(f"index value {index}")
            results['tran_A'] = "neg" # transition_df.iloc[index][transition_df_features[1]][:3] # first 3 character of transition string
            results['tran_B'] =  transition_df.iloc[index][transition_df_features[1]][:3] # first 3 character of transition string
            index = index + 1
        # results['data_group'] = file_name_prefix[0] # k = control group and p = patient group
        # Create DataFrame from the dictionary (this creates 1 row with all columns)
        df = pd.DataFrame([results])
        final_df =pd.concat([final_df, df], axis=0)

        counter = counter + 1
    final_df.to_csv(save_path, index=False)
    output_path = os.path.join(create_file_path("tran_scatplots"), f"{file_name}.png")
    #PlotCreator.create_scatter_plot_on_6transition_data(final_df,output_path=output_path)
   # PlotCreator.create_lineplot_on_6transition_data(final_df,output_path=output_path)
   # PlotCreator().trand_line(final_df)
    # POSITIVE TO POSITIVE , NEGATIVE TO NEGATIVE AND NEUTRAL TO NEUTRAL
    same_tran_plot_output = os.path.join(create_file_path("same_tran_plots"), f"{file_name}.png")
    # PlotCreator.create_6transition_scatter_plot(final_df,same_tran_plot_output)
    #print(f"final dataframe\n{final_df}")

    return





def read_final_feature_files_and_train_model(file_directory):

   # final_df = pd.DataFrame(columns=new_features)
    output_plt_path = create_file_path("final_plot")
    all_subject_dfs = []
    final_df_path = create_file_path("final_file")
    for file_name in os.listdir(file_directory):
        if file_name.startswith('~$'):
            continue
        try:
            temp_df = pd.read_csv(os.path.join(file_directory, file_name))

            print(f"reading file for train model - {file_name}")
            # Extract unique Subject ID from the filename (e.g., "K01" from "K01_StaEmdMnc.acq.csv")
            subject_id = file_name.split('_')[0]
            temp_df['Subject_ID'] = subject_id

            # Assign Group label based on the first letter of the Subject ID
            # 'K' stands for Control Group, 'P' stands for Patient Group
            temp_df['Group_Label'] = 'Control' if subject_id.startswith('K') else 'Patient'
            # Append this subject's data to our master list
            all_subject_dfs.append(temp_df)
        except PermissionError:
            print(f"Permission Denied {file_name} (Is it open elsewhere?)")
        except Exception as e:
            print(f"Other error on {file_name}: {e}")


    final_df = pd.concat(all_subject_dfs, ignore_index=True)
    final_df.to_csv(os.path.join(final_df_path,"emg_final.csv"))
    EMGSignalModel().train_LogisticRegressionModel(final_df) # not good at all
    EMGSignalModel().train_RandomForestClassifierModel(final_df)
    EMGSignalModel().train_SVMModel(final_df)
    #PlotCreator.create_scatter_plot_on_6transition_data(final_df, output_path=(os.path.join(output_plt_path, "final.png")))









def emg_program_starting_point():

    # read_files_neurokit_process_emg_signal_and_create_csv_file()
    #read_files_and_manual_processing_emg_signal_and_create_csv_file()
    #read_all_emg_signal_processed_files("D:\\My_Work\\SBI_work\\manual_process_CSV")  # manual_process_CSV
   #  read_created_features_files_and_draw_plot("D:\\My_Work\\SBI_work\\final_features")
    read_final_feature_files_and_train_model("D:\\My_Work\\SBI_work\\final_features")

































