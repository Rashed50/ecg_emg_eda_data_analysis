from emg_data_analysis import *



if __name__ == '__main__':
    print("I am Running Now")
   # read_files_neurokit_process_emg_signal_and_create_csv_file()
   # read_files_and_manual_processing_emg_signal_and_create_csv_file()
   # read_all_emg_signal_processed_files("D:\\My_Work\\SBI_work\\manual_process_CSV") # manual_process_CSV
    read_created_features_files_and_draw_plot("D:\\My_Work\\SBI_work\\man_final_features")
    print("Finished")