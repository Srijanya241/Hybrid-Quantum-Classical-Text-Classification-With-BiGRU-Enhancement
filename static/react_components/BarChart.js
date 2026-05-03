// === GET CANVAS CONTEXT ===
const ctx = document.getElementById("metricsChart").getContext("2d");

// === SHIMMER PLACEHOLDER DATA ===
const placeholderData = {
  labels: ["Existing", "Proposed", "Extension"],
  datasets: [
    {
      label: "Loading...",
      data: [0, 0, 0],
      backgroundColor: "rgba(200,200,200,0.3)",
      borderRadius: 20,
    },
  ],
};

// === CREATE PLACEHOLDER CHART ===
let metricsChart = new Chart(ctx, {
  type: "bar",
  data: placeholderData,
  options: {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { display: false },
      tooltip: { enabled: false },
    },
    animation: { duration: 1200, easing: "easeOutCubic" },
    scales: {
      y: {
        beginAtZero: true,
        max: 100, // <-- IMPORTANT for 0–100 scale
        ticks: {
          stepSize: 10,
          color: "#555",
          font: { size: 14, weight: "500" },
          callback: (value) => value + "%", // show percent symbol
        },
        grid: { color: "rgba(0,0,0,0.05)" },
      },
      x: {
        grid: { display: false },
        ticks: { color: "#333", font: { size: 13, weight: "500" } },
      },
    },
  },
});

// === LOAD REAL DATA WITH PREMIUM ANIMATION ===
setTimeout(() => {
  const graphData = JSON.parse(
    document.getElementById("graph-data").textContent
  );

  if (!Array.isArray(graphData)) {
    console.error("graphData is not an array:", graphData);
    return;
  }

  // Only two metrics in your project
  const metrics = ["Accuracy", "MCC"];
  const labels = graphData.map((d) => d.model);

  const colors = [
    "rgba(37,117,252,0.85)", // Accuracy
    "rgba(255,159,64,0.85)", // MCC
  ];

  const datasets = metrics.map((metric, i) => ({
    label: metric,
    data: graphData.map((d) => Number(d[metric])), // numbers in 0–100 range
    backgroundColor: colors[i],
    borderRadius: 10,
    hoverBackgroundColor: colors[i].replace("0.85", "1"),
    barPercentage: 0.8,
    categoryPercentage: 0.5,
  }));

  metricsChart.data.labels = labels;
  metricsChart.data.datasets = datasets;

  // Stylish legend + tooltip
  metricsChart.options.plugins.legend.display = true;
  metricsChart.options.plugins.legend.labels.color = "#333";
  metricsChart.options.plugins.legend.labels.font = { size: 14, weight: "600" };

  metricsChart.options.plugins.tooltip.enabled = true;
  metricsChart.options.plugins.tooltip.backgroundColor = "rgba(40,40,40,0.95)";
  metricsChart.options.plugins.tooltip.titleColor = "#fff";
  metricsChart.options.plugins.tooltip.bodyColor = "#fff";
  metricsChart.options.plugins.tooltip.callbacks = {
    label: function (ctx) {
      return ctx.dataset.label + ": " + ctx.raw.toFixed(2) + "%";
    },
  };

  metricsChart.options.scales.y.max = 100;
  metricsChart.options.scales.y.ticks.callback = (v) => v + "%";

  metricsChart.update({ duration: 1800, easing: "easeOutQuart" });
}, 1000);
