// Copyright (c) PODS-AI contributors
// SPDX-License-Identifier: MIT
using System.Diagnostics;
using System.Windows;
using System.Windows.Controls;

namespace DatasetManager
{
    /// <summary>
    /// Interaction logic for SamplesGridControl.xaml
    /// </summary>
    public partial class SamplesGridControl : UserControl
    {
        public event EventHandler<SampleRecord>? InferenceRequested;
        public event EventHandler<SampleRecord>? AcceptRequested;
        public event EventHandler<SampleRecord>? RejectRequested;
        public event EventHandler<SampleRecord>? RemoveRequested;

        public static readonly DependencyProperty InferenceEnabledProperty =
            DependencyProperty.Register(
                nameof(InferenceEnabled),
                typeof(bool),
                typeof(SamplesGridControl),
                new PropertyMetadata(true));

        public bool InferenceEnabled
        {
            get => (bool)GetValue(InferenceEnabledProperty);
            set => SetValue(InferenceEnabledProperty, value);
        }

        private void ListenButton_Click(object sender, RoutedEventArgs e)
        {
            if (sender is not Button button)
            {
                return;
            }

            if (button.DataContext is not SampleRecord sample)
            {
                return;
            }

            Process.Start(new ProcessStartInfo
            {
                FileName = sample.URI,
                UseShellExecute = true
            });
        }

        private void InferButton_Click(object sender, RoutedEventArgs e)
        {
            if (sender is Button button &&
                button.DataContext is SampleRecord sample)
            {
                InferenceRequested?.Invoke(this, sample);
            }
        }

        private void AcceptButton_Click(object sender, RoutedEventArgs e)
        {
            if (sender is Button button &&
                button.DataContext is SampleRecord sample)
            {
                AcceptRequested?.Invoke(this, sample);
            }
        }

        private void RejectButton_Click(object sender, RoutedEventArgs e)
        {
            if (sender is Button button &&
                button.DataContext is SampleRecord sample)
            {
                RejectRequested?.Invoke(this, sample);
            }
        }

        private void RemoveButton_Click(object sender, RoutedEventArgs e)
        {
            if (sender is Button button &&
                button.DataContext is SampleRecord sample)
            {
                RemoveRequested?.Invoke(this, sample);
            }
        }

        public static readonly DependencyProperty ShowReviewButtonsProperty =
            DependencyProperty.Register(
                nameof(ShowReviewButtons),
                typeof(bool),
                typeof(SamplesGridControl),
                new PropertyMetadata(false, OnShowReviewButtonsChanged));

        public static readonly DependencyProperty ShowRemoveButtonProperty =
            DependencyProperty.Register(
                nameof(ShowRemoveButton),
                typeof(bool),
                typeof(SamplesGridControl),
                new PropertyMetadata(false, OnShowRemoveButtonChanged));

        private static void OnShowReviewButtonsChanged(
            DependencyObject d,
            DependencyPropertyChangedEventArgs e)
        {
            ((SamplesGridControl)d).UpdateColumnVisibility();
        }

        private static void OnShowRemoveButtonChanged(
            DependencyObject d,
            DependencyPropertyChangedEventArgs e)
        {
            ((SamplesGridControl)d).UpdateColumnVisibility();
        }

        public bool ShowReviewButtons
        {
            get => (bool)GetValue(ShowReviewButtonsProperty);
            set => SetValue(ShowReviewButtonsProperty, value);
        }

        public bool ShowRemoveButton
        {
            get => (bool)GetValue(ShowRemoveButtonProperty);
            set => SetValue(ShowRemoveButtonProperty, value);
        }

        private void UpdateColumnVisibility()
        {
            if (SamplesDataGrid.Columns.Count < 2)
            {
                return;
            }

            var visibility = ShowRemoveButton ? Visibility.Visible : Visibility.Collapsed;

            SamplesDataGrid.Columns[^1].Visibility = visibility; // Remove

            visibility = ShowReviewButtons ? Visibility.Visible : Visibility.Collapsed;

            SamplesDataGrid.Columns[^2].Visibility = visibility; // Reject
            SamplesDataGrid.Columns[^3].Visibility = visibility; // Accept
        }

        public SamplesGridControl()
        {
            InitializeComponent();
            UpdateColumnVisibility();
        }
    }
}
