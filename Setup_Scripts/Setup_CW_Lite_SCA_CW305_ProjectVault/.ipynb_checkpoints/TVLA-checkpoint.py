# traceTVLA.py - Logan Reichling refactor, original author Austin Brownfield - Start 7/23/24
# Utilizes Welch's t-test to determine if the power consumption is independent of the intermediate values
# If the value exceeds 4.5, the null hypothesis can be rejected with 99.999% confidence, indicating a potential leak
#   o Does not guarantee that the traces can be exploited
import time
from datetime import datetime
import os
import sys
from math import sqrt
from operator import itemgetter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import variance
from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler

sbox = [
    # 0    1    2    3    4    5    6    7    8    9    a    b    c    d    e    f
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,  # 0
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,  # 1
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,  # 2
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,  # 3
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,  # 4
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,  # 5
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,  # 6
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,  # 7
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,  # 8
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,  # 9
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,  # a
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,  # b
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,  # c
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,  # d
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,  # e
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16  # f
]


def data_info(data):
    """
    This function prints the information about the dataset.
    :param data: Loaded NPZ file
    :return: None
    """
    # loading the dataset
    powerTraces, plainText, key = data['power_trace'], data['plain_text'], data['key']
    print('Shape of the power traces: ', powerTraces.shape)
    print('Shape of the plaintext   : ', plainText.shape)
    print('Ground Truth for the key : ', key)


def aesInternal(inp_data_byte, key_byte):
    """
    This function performs XOR operation between the input byte and key byte which is used as label.
    :param inp_data_byte: Input data (plaintext) byte
    :param key_byte: Key byte
    """
    inp_data_byte = inp_data_byte.astype(np.uint8)
    key_byte = key_byte.astype(np.uint8)
    return sbox[inp_data_byte ^ key_byte]


def loadDataTVLA(targetByte: int, startPOI: int, endPOI: int, fileName: str, numberOfTraces: int):
    """
    This function loads the specified file and generates features and labels for the dataset.
    :param targetByte: Target byte
    :param startPOI: Start point of interest window
    :param endPOI: End point of interest window
    :param fileName: Path of the file to load
    :param numberOfTraces: Number of traces to load
    """
    try:
        train_data_whole_pack = np.load(fileName)
        data_info(train_data_whole_pack)
    except OSError:
        print(f"[FATAL] -- Could not access {fileName}")
        sys.exit()

    powerTraces, traceLabels, keyByte = genFeaturesAndLabels256TVLA(train_data_whole_pack, targetByte, startPOI, endPOI)
    powerTraces = powerTraces[:numberOfTraces, :]
    traceLabels = traceLabels[:numberOfTraces]
    return powerTraces, traceLabels, keyByte


def genFeaturesAndLabels256TVLA(data, input_target_byte, startPOI, endPOI):
    """
    Generates features and labels for the passed NPZ dataset.
    :param data: Loaded NPZ file
    :param input_target_byte: Target byte
    :param startPOI: Start index of the power traces
    :param endPOI: End index of the power traces
    """
    powerTraces, plainText, key = data['power_trace'], data['plain_text'], data['key']
    keyByte = key[input_target_byte]

    traceLabels = []
    for i in range(plainText.shape[0]):
        text_i = plainText[i]
        label = aesInternal(text_i[input_target_byte], keyByte)  # key[i][input_key_byte]
        traceLabels.append(label)

    traceLabels = np.array(traceLabels)
    if not isinstance(powerTraces, np.ndarray):
        powerTraces = np.array(powerTraces)
    powerTraces = powerTraces[:, startPOI:endPOI]

    return powerTraces, traceLabels, keyByte


def calculateTVLAValues(arr):
    """
    This function calculates the mean, variance, and length of the array.
    :param arr: Numpy array
    :return: Returns the mean, variance, and length of the array.
    """
    average = np.average(arr)
    if np.isnan(average):
        average = 0
    var = np.var(arr, ddof=1)
    if np.isnan(var):
        var = 0
    length = len(arr)
    return average, var, length


def exportTVLAToCSV(tValues, startPOI, endPOI, tByte, outputDir):
    """
    This function saves the test vector leakage assessment results to a CSV file.
    :param tValues: T-values from TVLA
    :param startPOI: Start point of interest window
    :param endPOI: End point of interest window
    :param tByte: Target byte
    :param outputDir: Output directory for the CSV file
    :return: None
    """
    saveFileName = "TVLAResultsCSV" + str(tByte) + datetime.today().strftime("%Y.%m.%d_%H.%M.%S") + '.csv'
    exportFilePath = os.path.join(outputDir, saveFileName)

    data = zip(range(startPOI + 1, endPOI + 1), tValues)  # X: 0 to n, Y: t-values from TVLA
    tvlaDataFrame = pd.DataFrame(data)
    tvlaDataFrame.to_csv(exportFilePath, index=False, header=["Time", "T-Values"])
    print(f"Test vector leakage assessment results sucessfully saved to csv file: {exportFilePath}")


def print_testing_test_vector_leakage_assessment_results(mean, variance, size, list_name, name):
    """
    This function prints the test vector leakage assessment intermediate values.
    """
    print(f"For set: {name}")
    print(f"Set Elements: {list_name}")
    print(f"Mean: {mean}")
    print(f"Variance: {variance}")
    print(f"Size: {size}")


def compute_test_vector_leakage_assessment(powerTraces, traceLabels, keyByte, debug=False):
    """
    This function computes the test vector leakage assessment given the power traces, labels, and key byte value.
    :param powerTraces: Numpy array of power traces
    :param traceLabels: Generated labels for the power traces
    :param keyByte: Key byte value
    :param debug: Prints additional information if enabled
    :return:
    """
    t_vals = []
    for j in tqdm(range(np.shape(powerTraces)[1])):  # Each column (time sample) of the power_traces array is analyzed.
        curr_power_traces_col = powerTraces[:, j]
        Q0 = []  # Lists Q_0 and Q_1 are created.
        Q1 = []
        for k in range(np.shape(curr_power_traces_col)[0]):  # Each row of the current power_traces column is analyzed.
            # If the traceLabel in a trace is equal to the key byte, put it in the fixed set and the rest in the random set
            # When the intermediate value of encryption (after sbox) is equal to the key
            if traceLabels[k] == keyByte:
                Q0.append(curr_power_traces_col[k])
            else:
                Q1.append(curr_power_traces_col[k])

        # Calculate mean, variance, and length of both sets
        u0, v0, n0 = calculateTVLAValues(np.array(Q0))  # average, var, length
        u1, v1, n1 = calculateTVLAValues(np.array(Q1))
        denominator = (sqrt(((v0 / n0) if n0 != 0 else 0) + ((v1 / n1) if n1 != 0 else 0)))
        if denominator != 0:
            t = (u0 - u1) / denominator  # The t value is calculated and appended to a list of t_vals.
        else:
            t = 0
        t_vals.append(t)  # This list contains t_vals for every time sample.
        if debug:  # If debug is enabled, additional information will be printed to the screen.
            print("Round {}".format(j + 1))
            print_testing_test_vector_leakage_assessment_results(u0, v0, n0, Q0, "Q0")
            print_testing_test_vector_leakage_assessment_results(u1, v1, n1, Q1, "Q1")
            print("\tThe test vector leakage result is: {}".format(t))

    return t_vals


def tvlaGraph(tValues, startPOI, endPOI, targetByte, stepWidth, datasetStr, savePath):
    """
    This function generates a graph of the test vector leakage assessment results.
    :param tValues: List of t-values
    :param startPOI: Start point of interest window
    :param endPOI: End point of interest window
    :param targetByte: Target byte
    :param stepWidth: Step width for the x-axis
    :param datasetStr: Name of the dataset
    :param savePath: Output directory for the graph
    :return: None
    """

    # Big font
    # plt.rcParams.update({'font.size': 26})
    # plt.rc('legend', fontsize=26)
    # plt.rcParams.update({"font.size":16})
    plt.plot(np.arange(startPOI, endPOI), tValues, label="TVLA", color='b')
    plt.title(f"TVLA for Target Byte [{targetByte}]")
    plt.xlabel("Timestamp")
    plt.ylabel("T-Values")
    plt.axhline(y=4.5, color='r', linestyle='--')
    plt.axhline(y=-4.5, color='r', linestyle='--')
    # Set legend for 4.5 line
    plt.legend(["T-Values", '+/- 4.5'], loc="upper left", framealpha=1)

    # Set the x ticks and labels
    x_ticks = np.arange(startPOI, endPOI, stepWidth)
    plt.xticks(x_ticks, np.round(x_ticks, 0).astype(int))
    figure = plt.gcf()

    # plt.margins(x=0)  # Tight plot bounds (no starting and ending whitespace)
    ax = plt.gca()
    ax.set_xlim(startPOI - 1, endPOI + 1)

    # figure.set_size_inches(4, 3)
    plt.savefig(os.path.join(savePath, "TVLAResultGraph" + str(targetByte) +
                             datetime.today().strftime("%Y.%m.%d_%H.%M.%S") + ".png"), format="png")
    plt.savefig(os.path.join(savePath, "TVLAResultGraph" + str(targetByte) +
                             datetime.today().strftime("%Y.%m.%d_%H.%M.%S") + ".svg"), format="svg")

    plt.show()
    plt.clf()


def tvla(file_path, target_byte, attack_window, num_traces):
    startTVLATime = time.time()

    inputTraceFile = file_path
    saveDir = os.getcwd()
    targetedByte = target_byte
    startPOIWindow = int(attack_window.split("_")[0])
    endPOIWindow = int(attack_window.split("_")[1])
    stepSize = (endPOIWindow - startPOIWindow) // 8
    numTraces = num_traces
    scaler = MinMaxScaler()

    if not os.path.isdir(saveDir):
        os.makedirs(saveDir)

    # os.system(f"mkdir {os.path.join(saveDir, "TVLAResult")}")

    _, fileName = os.path.split(inputTraceFile)
    datasetName = fileName.split('.')[0]

    power_traces, labels, keyByte = loadDataTVLA(targetedByte, startPOIWindow, endPOIWindow, inputTraceFile, numTraces)
    # tmp = []
    # for power_trace in power_traces:
    #     tmp.append(scaler.fit_transform(power_trace.reshape(-1, 1)).flatten())
    # power_traces = scaler.fit_transform(power_traces)
    # plt.plot(power_traces[10])
    # plt.show()
    # power_traces = np.array(tmp)
    tvlaValues = compute_test_vector_leakage_assessment(power_traces, labels, keyByte, debug=False)
    doubleList = list(zip(range(len(tvlaValues)), np.abs(tvlaValues)))
    topPOIsList = sorted(doubleList, key=itemgetter(1), reverse=True)[:10]
    # for i in range(len(topPOIsList)):
    #     topPOIsList[i] = topPOIsList[i][0]
    print("Top 10 TVLA POIs: ", topPOIsList)

    # Create graph and save the results to a CSV file
    # exportTVLAToCSV(tvlaValues, startPOIWindow, endPOIWindow, targetedByte, saveDir)
    tvlaGraph(tvlaValues, startPOIWindow, endPOIWindow, targetedByte, stepSize, datasetName, saveDir)
    # np.savez(os.path.join(saveDir, "TVLAResult", "TVLA_ProjectVault_HammingWeight.npz"), tvlaValues=tvlaValues)
    endTVLATime = time.time()
    totalTVLATime = endTVLATime - startTVLATime
    print(f"Total TVLA Time: {totalTVLATime:.2f}")
    # with open(os.path.join(saveDir, "TVLAResult", f"tvla_{datetime.today().strftime("%Y.%m.%d_%H.%M.%S")}.log"), "w") as f:
    #     f.write(" ".join(sys.argv) + "\n")
    #     f.write(f"Total TVLA Time: {totalTVLATime:.2f}\n")

    np.savez(inputTraceFile.split("/")[-1].split(".")[0] + "_tvla_values.npz", y=tvlaValues)

