// Copyright (c) PODS-AI contributors
// SPDX-License-Identifier: MIT
using System.Windows;

namespace DatasetManager
{
    /// <summary>
    /// Interaction logic for App.xaml
    /// </summary>
    public partial class App : Application
    {
        public static CosmosDBHelper? CosmosDB { get; private set; }

        public static bool IsCosmosAvailable => CosmosDB != null;

        public static string CosmosUnavailableReason { get; private set; } = "";

        protected override void OnStartup(StartupEventArgs e)
        {
            try
            {
                CosmosDB = new CosmosDBHelper();
            }
            catch (Exception ex)
            {
                // Cosmos is only needed for finding false positives; local review, inference, and Save still work.
                CosmosDB = null;
                CosmosUnavailableReason = $"CosmosDB is unavailable: {ex.Message}";
            }

            base.OnStartup(e);
        }

        protected override void OnExit(ExitEventArgs e)
        {
            CosmosDB?.Dispose();

            base.OnExit(e);
        }
    }
}
