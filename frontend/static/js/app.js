fetch("http://localhost:5000/attendance")
  .then(res => res.json())
  .then(data => {
    const table = document.getElementById("attendanceTable");
    data.forEach(row => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${row[0]}</td><td>${row[1]}</td><td>${row[2]}</td>`;
      table.appendChild(tr);
    });
  });
