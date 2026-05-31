from matplotlib import pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

class PlotCreator:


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