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
        public static CosmosDBHelper CosmosDB { get; private set; } = null!;

        protected override void OnStartup(StartupEventArgs e)
        {
            CosmosDB = new CosmosDBHelper();

            base.OnStartup(e);
        }

        protected override void OnExit(ExitEventArgs e)
        {
            CosmosDB?.Dispose();

            base.OnExit(e);
        }
    }
}
