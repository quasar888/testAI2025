
using System;
using System.IO;
using System.Text;
using System.Linq;

namespace BasicNeuralNetwork
{
    public class NeuralNetwork
    {
        private Random random = new Random();

        // Network parameters
        private int inputSize;
        private int hiddenSize;
        private int outputSize;

        // Weights and biases
        private double[,] weightsInputHidden;
        private double[,] weightsHiddenOutput;
        private double[] biasHidden;
        private double[] biasOutput;

        // Learning rate
        private double learningRate;

        public NeuralNetwork(int inputSize, int hiddenSize, int outputSize, double learningRate = 0.1)
        {
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.outputSize = outputSize;
            this.learningRate = learningRate;

            InitializeWeights();
        }

        private void InitializeWeights()
        {
            // Initialize weights with random values between -1 and 1
            weightsInputHidden = new double[inputSize, hiddenSize];
            weightsHiddenOutput = new double[hiddenSize, outputSize];
            biasHidden = new double[hiddenSize];
            biasOutput = new double[outputSize];

            for (int i = 0; i < inputSize; i++)
                for (int j = 0; j < hiddenSize; j++)
                    weightsInputHidden[i, j] = random.NextDouble() * 2 - 1;

            for (int i = 0; i < hiddenSize; i++)
                for (int j = 0; j < outputSize; j++)
                    weightsHiddenOutput[i, j] = random.NextDouble() * 2 - 1;

            for (int i = 0; i < hiddenSize; i++)
                biasHidden[i] = random.NextDouble() * 2 - 1;

            for (int i = 0; i < outputSize; i++)
                biasOutput[i] = random.NextDouble() * 2 - 1;
        }

        private double Sigmoid(double x)
        {
            return 1.0 / (1.0 + Math.Exp(-x));
        }

        private double SigmoidDerivative(double x)
        {
            return x * (1 - x);
        }

        public double[] FeedForward(double[] inputs)
        {
            double[] hiddenOutputs = new double[hiddenSize];
            double[] finalOutputs = new double[outputSize];

            // Calculate hidden layer outputs
            for (int j = 0; j < hiddenSize; j++)
            {
                double sum = 0;
                for (int i = 0; i < inputSize; i++)
                    sum += inputs[i] * weightsInputHidden[i, j];
                hiddenOutputs[j] = Sigmoid(sum + biasHidden[j]);
            }

            // Calculate output layer outputs
            for (int j = 0; j < outputSize; j++)
            {
                double sum = 0;
                for (int i = 0; i < hiddenSize; i++)
                    sum += hiddenOutputs[i] * weightsHiddenOutput[i, j];
                finalOutputs[j] = Sigmoid(sum + biasOutput[j]);
            }

            return finalOutputs;
        }

        public void Train(double[] inputs, double[] targets)
        {
            // Forward pass
            double[] hiddenOutputs = new double[hiddenSize];
            double[] finalOutputs = new double[outputSize];

            // Calculate hidden layer outputs
            for (int j = 0; j < hiddenSize; j++)
            {
                double sum = 0;
                for (int i = 0; i < inputSize; i++)
                    sum += inputs[i] * weightsInputHidden[i, j];
                hiddenOutputs[j] = Sigmoid(sum + biasHidden[j]);
            }

            // Calculate output layer outputs
            for (int j = 0; j < outputSize; j++)
            {
                double sum = 0;
                for (int i = 0; i < hiddenSize; i++)
                    sum += hiddenOutputs[i] * weightsHiddenOutput[i, j];
                finalOutputs[j] = Sigmoid(sum + biasOutput[j]);
            }

            // Backpropagation
            double[] outputErrors = new double[outputSize];
            double[] hiddenErrors = new double[hiddenSize];

            // Calculate output layer errors
            for (int i = 0; i < outputSize; i++)
                outputErrors[i] = targets[i] - finalOutputs[i];

            // Calculate hidden layer errors
            for (int i = 0; i < hiddenSize; i++)
            {
                double error = 0;
                for (int j = 0; j < outputSize; j++)
                    error += outputErrors[j] * weightsHiddenOutput[i, j];
                hiddenErrors[i] = error;
            }

            // Update weights and biases
            for (int i = 0; i < hiddenSize; i++)
            {
                for (int j = 0; j < outputSize; j++)
                {
                    weightsHiddenOutput[i, j] += learningRate * outputErrors[j] *
                        SigmoidDerivative(finalOutputs[j]) * hiddenOutputs[i];
                }
            }

            for (int i = 0; i < inputSize; i++)
            {
                for (int j = 0; j < hiddenSize; j++)
                {
                    weightsInputHidden[i, j] += learningRate * hiddenErrors[j] *
                        SigmoidDerivative(hiddenOutputs[j]) * inputs[i];
                }
            }

            // Update biases
            for (int i = 0; i < outputSize; i++)
                biasOutput[i] += learningRate * outputErrors[i] * SigmoidDerivative(finalOutputs[i]);

            for (int i = 0; i < hiddenSize; i++)
                biasHidden[i] += learningRate * hiddenErrors[i] * SigmoidDerivative(hiddenOutputs[i]);
        }

        public void SaveWeights(string filePath)
        {
            using (StreamWriter writer = new StreamWriter(filePath))
            {
                // Write dimensions
                writer.WriteLine($"{inputSize},{hiddenSize},{outputSize}");

                // Write input-hidden weights
                for (int i = 0; i < inputSize; i++)
                    for (int j = 0; j < hiddenSize; j++)
                        writer.WriteLine(weightsInputHidden[i, j]);

                // Write hidden-output weights
                for (int i = 0; i < hiddenSize; i++)
                    for (int j = 0; j < outputSize; j++)
                        writer.WriteLine(weightsHiddenOutput[i, j]);

                // Write biases
                for (int i = 0; i < hiddenSize; i++)
                    writer.WriteLine(biasHidden[i]);

                for (int i = 0; i < outputSize; i++)
                    writer.WriteLine(biasOutput[i]);
            }
        }

        public void LoadWeights(string filePath)
        {
            if (!File.Exists(filePath))
                throw new FileNotFoundException("Weights file not found");

            string[] lines = File.ReadAllLines(filePath);
            int index = 0;

            // Read dimensions
            string[] dimensions = lines[index++].Split(',');
            int savedInputSize = int.Parse(dimensions[0]);
            int savedHiddenSize = int.Parse(dimensions[1]);
            int savedOutputSize = int.Parse(dimensions[2]);

            if (savedInputSize != inputSize || savedHiddenSize != hiddenSize || savedOutputSize != outputSize)
                throw new InvalidOperationException("Network dimensions don't match saved weights");

            // Read input-hidden weights
            for (int i = 0; i < inputSize; i++)
                for (int j = 0; j < hiddenSize; j++)
                    weightsInputHidden[i, j] = double.Parse(lines[index++]);

            // Read hidden-output weights
            for (int i = 0; i < hiddenSize; i++)
                for (int j = 0; j < outputSize; j++)
                    weightsHiddenOutput[i, j] = double.Parse(lines[index++]);

            // Read biases
            for (int i = 0; i < hiddenSize; i++)
                biasHidden[i] = double.Parse(lines[index++]);

            for (int i = 0; i < outputSize; i++)
                biasOutput[i] = double.Parse(lines[index++]);
        }
    }

    class Program
    {
        static void Main(string[] args)
        {
            // Create a neural network with 2 inputs, 2 hidden neurons, and 1 output
            NeuralNetwork nn = new NeuralNetwork(2, 2, 1, 0.5);
            string weightsFile = "weights.txt";

            // XOR training data (inputs and expected outputs)
            double[][] trainingInputs = new double[][]
            {
                new double[] {0, 0},
                new double[] {0, 1},
                new double[] {1, 0},
                new double[] {1, 1}
            };

            double[][] trainingOutputs = new double[][]
            {
                new double[] {0},
                new double[] {1},
                new double[] {1},
                new double[] {0}
            };

            Console.WriteLine("Training Neural Network on XOR problem...");

            // Train the network
            for (int epoch = 0; epoch < 10000; epoch++)
            {
                for (int i = 0; i < trainingInputs.Length; i++)
                {
                    nn.Train(trainingInputs[i], trainingOutputs[i]);
                }

                if (epoch % 1000 == 0)
                {
                    double error = 0;
                    for (int i = 0; i < trainingInputs.Length; i++)
                    {
                        double[] output = nn.FeedForward(trainingInputs[i]);
                        error += Math.Abs(trainingOutputs[i][0] - output[0]);
                    }
                    Console.WriteLine($"Epoch {epoch}, Error: {error / trainingInputs.Length:F4}");
                }
            }

            // Save trained weights
            nn.SaveWeights(weightsFile);
            Console.WriteLine("Weights saved to weights.txt");

            // Test the network
            Console.WriteLine("\nTesting trained network:");
            for (int i = 0; i < trainingInputs.Length; i++)
            {
                double[] output = nn.FeedForward(trainingInputs[i]);
                Console.WriteLine($"Input: [{trainingInputs[i][0]}, {trainingInputs[i][1]}] -> Output: {output[0]:F4}, Expected: {trainingOutputs[i][0]}");
            }

            // Create a new network and load weights
            Console.WriteLine("\nCreating new network and loading saved weights...");
            NeuralNetwork nn2 = new NeuralNetwork(2, 2, 1);
            nn2.LoadWeights(weightsFile);

            // Test the loaded network
            Console.WriteLine("Testing loaded network:");
            for (int i = 0; i < trainingInputs.Length; i++)
            {
                double[] output = nn2.FeedForward(trainingInputs[i]);
                Console.WriteLine($"Input: [{trainingInputs[i][0]}, {trainingInputs[i][1]}] -> Output: {output[0]:F4}, Expected: {trainingOutputs[i][0]}");
            }

            Console.WriteLine("\nPress any key to exit...");
            Console.ReadKey();
        }
    }
}